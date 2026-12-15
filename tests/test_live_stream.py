"""Offline CPU tests for LiveDiffusionStream, live CLI wiring, and DAAM accumulation."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
import stat
import sys
import threading
import time
import tomllib
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest
import torch

from caliper_diffusion import attribution, capture
from caliper_diffusion.architecture import SLABS, SLAB_OFFSETS, SLABS_PACKED_SHAPE, pack_slabs
from caliper_diffusion.caliper_record import write_recording
from caliper_diffusion.instrumentation import CaptureHooks
from caliper_diffusion.live_stream import (
    ATTENTION_MODULE_VIEWS,
    ATTENTION_VIEW_NAMES,
    DaamAccumulator,
    LiveDiffusionStream,
    _holder_device_and_scope,
    extract_words,
    is_live_enabled,
)

REEF_TOKENS = (
    "<|startoftext|>",
    "a",
    "coral",
    "reef",
    ",",
    "underwater",
    "photograph",
    ",",
    "soft",
    "light",
    "<|endoftext|>",
)
REEF_WORDS = extract_words(REEF_TOKENS, len(REEF_TOKENS))


def _stream_url_from_http(url: str) -> str:
    parts = urlsplit(url.strip())
    token = parse_qs(parts.query)["token"][0]
    return f"ws://{parts.hostname}:{parts.port}/v3/stream?token={token}"


def _synthetic_eval_payload(evaluation: int, rng: np.random.Generator):
    slab_maps = {
        spec["name"]: rng.uniform(0.1 * evaluation, 1.0 + evaluation, (spec["res"], spec["res"])).astype(np.float32)
        for spec in SLABS
    }
    slab_ch = {
        spec["name"]: {
            "mean": rng.uniform(-1.0, 1.0, (spec["ch"],)).astype(np.float32),
            "std": rng.uniform(0.1, 2.0, (spec["ch"],)).astype(np.float32),
            "max": rng.uniform(1.0, 5.0, (spec["ch"],)).astype(np.float32),
        }
        for spec in SLABS
    }
    attention = {
        path: rng.uniform(0.0, 1.0, (77, 16, 16)).astype(np.float32)
        for path, _ in ATTENTION_MODULE_VIEWS
    }
    x0_128 = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
    x0_512 = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
    daam_tokens = rng.uniform(0.0, 2.0, (len(REEF_TOKENS), 64, 64)).astype(np.float32)
    word_indices = [w["index"] for w in REEF_WORDS]
    daam_words = daam_tokens[word_indices]
    return slab_maps, slab_ch, attention, x0_128, x0_512, daam_words, daam_tokens, word_indices


def test_live_stream_delivers_step_by_step_before_subsequent_evaluations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("caliper")
    from caliper import _wire as wire
    from websockets.sync.client import connect

    caliper_dir = tmp_path / "caliper-data"
    caliper_dir.mkdir()
    link_file = tmp_path / "run-link.txt"
    monkeypatch.setenv("CALIPER_DATA_DIR", str(caliper_dir))
    monkeypatch.setenv("CALIPER_SESSION", "0")
    monkeypatch.setenv("CALIPER_RUN_LINK_FILE", str(link_file))
    monkeypatch.delenv("CALIPER_NETIO", raising=False)
    monkeypatch.delenv("CALIPER_TEST_NO_WINDOW", raising=False)

    watched_views = (
        "latent",
        "mid",
        "up3",
        "slabs_packed",
        "slab_stats",
        "attn/down2.0",
        "attn/mean",
        "x0",
        "x0_full",
        "eval_meta",
        "daam_words",
        "daam_tokens",
        "daam_ranges",
    )
    total_evals = 4
    received: dict[tuple[str, int], tuple[np.ndarray, float, dict]] = {}
    series_values: list[float] = []
    seen_view_names: set[str] = set()
    step_events = {e: threading.Event() for e in range(1, total_evals + 1)}
    sub_errors: list[BaseException] = []
    stop_sub = threading.Event()
    link_text_holder: list[str] = []

    def subscriber() -> None:
        try:
            deadline = time.monotonic() + 5.0
            while not link_file.is_file() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert link_file.is_file(), "CALIPER_RUN_LINK_FILE was not created"
            raw_link = link_file.read_text(encoding="utf-8")
            link_text_holder.append(raw_link)
            ws_url = _stream_url_from_http(raw_link)

            with connect(
                ws_url,
                max_size=None,
                compression=None,
                ping_interval=None,
                close_timeout=1,
                proxy=None,
            ) as ws:
                ws.send(
                    wire.encode(
                        wire.Hello(
                            "viewer",
                            [wire.CAP_TIMELINES, wire.CAP_CONTROLS, wire.CAP_SELECTION],
                            {"name": "test-live-stream", "version": "0.1.0"},
                        )
                    )
                )
                subscribed: set[str] = set()
                next_sub = 1
                while not stop_sub.is_set():
                    try:
                        frame = ws.recv(timeout=0.5)
                    except TimeoutError:
                        continue
                    except Exception:
                        break
                    msg = wire.decode(frame)
                    if isinstance(msg, wire.Views):
                        for entry in msg.views:
                            name = entry["name"]
                            seen_view_names.add(name)
                            if (
                                (name in watched_views and entry.get("sources"))
                                or name == "timestep"
                            ) and name not in subscribed:
                                subscribed.add(name)
                                ws.send(
                                    wire.encode(
                                        wire.Subscribe(next_sub, name, request_id=next_sub, max_rate=240)
                                    )
                                )
                                next_sub += 1
                    elif isinstance(msg, wire.Snapshot):
                        step = int(msg.stamp.array()[0]) if msg.stamp is not None else 0
                        arr = msg.data.array().copy()
                        meta = {"vmin": msg.vmin, "vmax": msg.vmax, "kind": int(msg.kind)}
                        received[(msg.view, step)] = (arr, time.monotonic(), meta)
                        if step in step_events and all((v, step) in received for v in watched_views):
                            step_events[step].set()
                    elif isinstance(msg, wire.Series) and msg.view == "timestep":
                        series_values.extend(float(v) for v in msg.values.array().tolist())
        except BaseException as exc:  # pragma: no cover - surfaced in main thread
            sub_errors.append(exc)

    thread = threading.Thread(target=subscriber, daemon=True)
    thread.start()

    rng = np.random.default_rng(123)
    expected_payloads = {}
    eval_start_times: dict[int, float] = {}
    timesteps = [981, 961, 961, 941]
    inference_steps = [1, 1, 2, 3]
    corrections = [False, True, False, False]

    with LiveDiffusionStream(
        valid_tokens=len(REEF_TOKENS),
        words=REEF_WORDS,
        include_slabs=True,
        include_attention=True,
        include_daam=True,
    ) as stream:
        assert stream.wait_viewer == 3.0
        assert stream.server is not None
        assert link_file.is_file()
        assert stat.S_IMODE(link_file.stat().st_mode) == 0o600
        assert link_file.read_text(encoding="utf-8") == stream.server.url + "\n"

        for e in range(1, total_evals + 1):
            payload = _synthetic_eval_payload(e, rng)
            expected_payloads[e] = payload
            slab_maps, slab_ch, attention, x0_128, x0_512, daam_words, daam_tokens, word_indices = payload
            eval_start_times[e] = time.monotonic()
            stream.publish_evaluation(
                e,
                inference_step=inference_steps[e - 1],
                timestep=timesteps[e - 1],
                startup_correction=corrections[e - 1],
                x0_128=x0_128,
                x0_512=x0_512,
                slab_maps=slab_maps,
                slab_channel_stats=slab_ch,
                attention=attention,
                daam_words_3d=daam_words,
                daam_tokens_3d=daam_tokens,
                daam_word_indices=word_indices,
            )
            # Prove snapshots for evaluation e arrive BEFORE evaluation e+1 executes.
            assert step_events[e].wait(timeout=3.0), (
                f"Evaluation {e} did not arrive live before next step; "
                f"missing={[v for v in watched_views if (v, e) not in received]}"
            )

        # Wait briefly for the final timestep series frame.
        series_deadline = time.monotonic() + 2.0
        while len(series_values) < total_evals and time.monotonic() < series_deadline:
            time.sleep(0.01)

    stop_sub.set()
    thread.join(timeout=3.0)
    assert not sub_errors, f"Subscriber thread failed: {sub_errors!r}"
    assert link_text_holder and link_text_holder[0].endswith("\n")

    # Every configured view was offered.
    expected_offered = set(
        [s["name"] for s in SLABS]
        + ["slabs_packed", "slab_stats", *ATTENTION_VIEW_NAMES, "attn/mean", "x0", "x0_full", "eval_meta",
           "daam_words", "daam_tokens", "daam_ranges"]
    )
    assert expected_offered <= seen_view_names

    # Verify live monotonic ordering across evaluations and exact lossless values.
    for e in range(1, total_evals + 1):
        slab_maps, slab_ch, attention, x0_128, x0_512, daam_words, daam_tokens, word_indices = expected_payloads[e]
        for view_name in watched_views:
            _, arrived_at, _ = received[(view_name, e)]
            if e < total_evals:
                assert arrived_at <= eval_start_times[e + 1], (
                    f"{view_name} eval {e} arrived after eval {e + 1} started"
                )

        for slab_name in ("latent", "mid", "up3"):
            arr, _, meta = received[(slab_name, e)]
            assert arr.dtype == np.float32
            np.testing.assert_array_equal(arr, slab_maps[slab_name])
            p1, p99 = np.percentile(slab_maps[slab_name], [1.0, 99.0])
            assert meta["vmin"] == pytest.approx(float(p1), rel=1e-5)
            assert meta["vmax"] == pytest.approx(float(p99), rel=1e-5)

        packed_arr, _, _ = received[("slabs_packed", e)]
        assert packed_arr.shape == SLABS_PACKED_SHAPE == (468, 64)
        assert packed_arr.dtype == np.float32
        np.testing.assert_array_equal(packed_arr, pack_slabs(slab_maps))
        packed_flat = packed_arr.reshape(-1)
        for spec in SLABS:
            name = spec["name"]
            res = spec["res"]
            start = SLAB_OFFSETS[name]
            np.testing.assert_array_equal(
                packed_flat[start : start + res * res].reshape(res, res),
                slab_maps[name],
            )

        stats_arr, _, _ = received[("slab_stats", e)]
        assert stats_arr.shape == (18, 6)
        assert stats_arr.dtype == np.float32
        for idx, spec in enumerate(SLABS):
            name = spec["name"]
            slab_2d = slab_maps[name]
            p1, p99 = np.percentile(slab_2d, [1.0, 99.0])
            expected_row = np.array(
                [
                    float(p1),
                    float(p99),
                    float(np.min(slab_2d)),
                    float(np.max(slab_2d)),
                    float(np.mean(slab_2d)),
                    float(spec["res"]),
                ],
                dtype=np.float32,
            )
            np.testing.assert_allclose(stats_arr[idx], expected_row, rtol=1e-6, atol=1e-6)

        attn0_arr, _, _ = received[("attn/down2.0", e)]
        assert attn0_arr.shape == (len(REEF_TOKENS) * 16, 16)
        assert attn0_arr.dtype == np.float32
        assert np.isfinite(attn0_arr).all()
        first_path = ATTENTION_MODULE_VIEWS[0][0]
        np.testing.assert_array_equal(attn0_arr.reshape(len(REEF_TOKENS), 16, 16), attention[first_path][: len(REEF_TOKENS)])

        attn_mean_arr, _, _ = received[("attn/mean", e)]
        expected_mean = np.mean(
            np.stack([attention[p][: len(REEF_TOKENS)] for p, _ in ATTENTION_MODULE_VIEWS], axis=0),
            axis=0,
            dtype=np.float32,
        )
        np.testing.assert_array_equal(attn_mean_arr.reshape(len(REEF_TOKENS), 16, 16), expected_mean)

        x0_arr, _, _ = received[("x0", e)]
        assert x0_arr.shape == (128, 128, 4)
        assert x0_arr.dtype == np.uint8
        np.testing.assert_array_equal(x0_arr[..., :3], x0_128)
        assert (x0_arr[..., 3] == 255).all()

        x0_full_arr, _, _ = received[("x0_full", e)]
        assert x0_full_arr.shape == (512, 512, 4)
        assert x0_full_arr.dtype == np.uint8
        np.testing.assert_array_equal(x0_full_arr[..., :3], x0_512)
        assert (x0_full_arr[..., 3] == 255).all()

        meta_arr, _, _ = received[("eval_meta", e)]
        assert meta_arr.shape == (1, 4)
        assert meta_arr.dtype == np.float32
        np.testing.assert_array_equal(
            meta_arr,
            np.array([[float(e), float(inference_steps[e - 1]), float(timesteps[e - 1]), float(corrections[e - 1])]], dtype=np.float32),
        )

        words_arr, _, _ = received[("daam_words", e)]
        assert words_arr.shape == (len(REEF_WORDS) * 64, 64)
        assert words_arr.dtype == np.float32
        np.testing.assert_array_equal(words_arr.reshape(len(REEF_WORDS), 64, 64), daam_words)

        tokens_arr, _, _ = received[("daam_tokens", e)]
        assert tokens_arr.shape == (len(REEF_TOKENS) * 16, 256)
        assert tokens_arr.dtype == np.float32
        np.testing.assert_array_equal(tokens_arr.reshape(len(REEF_TOKENS), 64, 64), daam_tokens)

        ranges_arr, _, _ = received[("daam_ranges", e)]
        assert ranges_arr.shape == (len(REEF_WORDS), 3)
        assert ranges_arr.dtype == np.float32
        for idx, tok_idx in enumerate(word_indices):
            np.testing.assert_allclose(
                ranges_arr[idx],
                [float(tok_idx), float(daam_words[idx].min()), float(daam_words[idx].max())],
                rtol=1e-6,
                atol=1e-6,
            )

    assert series_values == [float(t) for t in timesteps]


def test_live_stream_stop_action_exits_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("caliper")
    from caliper import _wire as wire
    from websockets.sync.client import connect

    caliper_dir = tmp_path / "caliper-stop"
    caliper_dir.mkdir()
    link_file = tmp_path / "stop-link.txt"
    monkeypatch.setenv("CALIPER_DATA_DIR", str(caliper_dir))
    monkeypatch.setenv("CALIPER_SESSION", "0")
    monkeypatch.delenv("CALIPER_NETIO", raising=False)
    monkeypatch.delenv("CALIPER_TEST_NO_WINDOW", raising=False)

    saw_reply = threading.Event()
    errors: list[BaseException] = []

    def stopper() -> None:
        try:
            deadline = time.monotonic() + 4.0
            while not link_file.is_file() and time.monotonic() < deadline:
                time.sleep(0.01)
            ws_url = _stream_url_from_http(link_file.read_text(encoding="utf-8"))
            with connect(ws_url, max_size=None, compression=None, ping_interval=None, proxy=None) as ws:
                ws.send(
                    wire.encode(
                        wire.Hello(
                            "viewer",
                            [wire.CAP_CONTROLS, wire.CAP_TIMELINES],
                            {"name": "stop-probe", "version": "0.1"},
                        )
                    )
                )
                sent = False
                while True:
                    try:
                        msg = wire.decode(ws.recv(timeout=2.0))
                    except Exception:
                        break
                    if isinstance(msg, wire.Controls) and not sent:
                        if any(action["name"] == "caliper.stop" for action in msg.actions):
                            sent = True
                            ws.send(wire.encode(wire.Control(9, wire.OP_RUN, name="caliper.stop")))
                    elif isinstance(msg, wire.ControlReply) and msg.request_id == 9:
                        saw_reply.set()
                        break
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    thread = threading.Thread(target=stopper, daemon=True)
    thread.start()

    x0_128 = np.zeros((128, 128, 3), dtype=np.uint8)
    x0_512 = np.zeros((512, 512, 3), dtype=np.uint8)
    with pytest.raises(SystemExit) as exc_info:
        with LiveDiffusionStream(
            valid_tokens=len(REEF_TOKENS),
            words=REEF_WORDS,
            include_slabs=False,
            include_attention=False,
            include_daam=False,
            wait_viewer=2.0,
            link_file=link_file,
        ) as stream:
            for e in range(1, 30):
                stream.publish_evaluation(
                    e,
                    inference_step=e,
                    timestep=981 - e,
                    startup_correction=False,
                    x0_128=x0_128,
                    x0_512=x0_512,
                )
                time.sleep(0.03)

    thread.join(timeout=3.0)
    assert not errors, f"Stopper thread failed: {errors!r}"
    assert exc_info.value.code == 0
    assert saw_reply.is_set()


def test_live_stream_followed_by_caliper_recorder_in_same_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("caliper")
    caliper_dir = tmp_path / "caliper-data"
    caliper_dir.mkdir()
    monkeypatch.setenv("CALIPER_DATA_DIR", str(caliper_dir))
    monkeypatch.setenv("CALIPER_SESSION", "0")
    monkeypatch.delenv("CALIPER_NETIO", raising=False)
    monkeypatch.delenv("CALIPER_TEST_NO_WINDOW", raising=False)

    x0_128 = np.zeros((128, 128, 3), dtype=np.uint8)
    x0_512 = np.zeros((512, 512, 3), dtype=np.uint8)
    x0_128.setflags(write=False)
    x0_512.setflags(write=False)
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        with LiveDiffusionStream(
            valid_tokens=len(REEF_TOKENS),
            words=REEF_WORDS,
            wait_viewer=0.0,
        ) as stream:
            stream.publish_evaluation(
                1,
                inference_step=1,
                timestep=981,
                startup_correction=False,
                x0_128=x0_128,
                x0_512=x0_512,
            )
    assert not [w for w in caught if "not writable" in str(w.message)]

    maps = {"latent": np.ones((2, 8, 8), dtype=np.float32)}
    summary = write_recording(maps, tmp_path / "after-live.calrec")
    assert summary["steps"] == [1, 2]
    assert summary["snapshots"] == 2


def test_configure_environment_live_and_offline_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in (
        "CALIPER_LIVE",
        "CALIPER_RUN_DIR",
        "CALIPER_NETIO",
        "CALIPER_TEST_NO_WINDOW",
        "CALIPER_SESSION",
        "CALIPER_DATA_DIR",
        "HF_HOME",
    ):
        monkeypatch.delenv(key, raising=False)

    assert is_live_enabled(False) is False
    capture.configure_environment(tmp_path / "offline")
    assert os.environ["CALIPER_NETIO"] == "0"
    assert os.environ["CALIPER_TEST_NO_WINDOW"] == "1"

    for key in ("CALIPER_NETIO", "CALIPER_TEST_NO_WINDOW", "CALIPER_SESSION"):
        monkeypatch.delenv(key, raising=False)

    capture.configure_environment(tmp_path / "live-flag", live=True)
    assert "CALIPER_NETIO" not in os.environ
    assert "CALIPER_TEST_NO_WINDOW" not in os.environ
    assert os.environ["CALIPER_SESSION"] == "0"

    monkeypatch.delenv("CALIPER_SESSION", raising=False)
    monkeypatch.setenv("CALIPER_RUN_DIR", str(tmp_path / "hosted"))
    assert is_live_enabled(False) is True
    capture.configure_environment(tmp_path / "hosted")
    assert "CALIPER_NETIO" not in os.environ
    assert "CALIPER_TEST_NO_WINDOW" not in os.environ
    assert os.environ["CALIPER_SESSION"] == "0"


def test_cli_live_flags_and_hosted_run_dir_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CALIPER_RUN_DIR", raising=False)
    captured_calls: list[tuple[Path, dict]] = []

    def fake_capture_run(root: Path, **kwargs) -> dict:
        captured_calls.append((root, kwargs))
        return {}

    monkeypatch.setattr(capture, "run", fake_capture_run)
    out = tmp_path / "explicit"
    capture.main(
        [
            "-o",
            str(out),
            "--live",
            "--with-daam",
            "--wait-viewer",
            "1.5",
            "--hold-seconds",
            "0.25",
            "--no-export",
        ]
    )
    assert captured_calls == [
        (
            out.resolve(),
            {
                "accept_license": False,
                "live": True,
                "with_daam": True,
                "wait_viewer": 1.5,
                "hold_seconds": 0.25,
                "no_export": True,
            },
        )
    ]

    hosted_dir = tmp_path / "hosted-run"
    hosted_dir.mkdir()
    monkeypatch.setenv("CALIPER_RUN_DIR", str(hosted_dir))
    captured_calls.clear()
    capture.main([])
    assert captured_calls == [((hosted_dir / "capture").resolve(), {"accept_license": False})]

    attr_calls: list[tuple[Path, dict]] = []

    def fake_attr_run(root: Path, **kwargs) -> dict:
        attr_calls.append((root, kwargs))
        return {"evaluations": 51}

    monkeypatch.setattr(attribution, "run", fake_attr_run)
    attribution.main(["-o", str(tmp_path / "attr"), "--live", "--wait-viewer", "2.0", "--hold-seconds", "0.5"])
    assert attr_calls == [
        (
            Path.cwd(),
            {
                "output": tmp_path / "attr",
                "accept_license": False,
                "live": True,
                "wait_viewer": 2.0,
                "hold_seconds": 0.5,
            },
        )
    ]


def test_daam_accumulator_chains_with_capture_hooks() -> None:
    from diffusers import UNet2DConditionModel
    from diffusers.models.attention_processor import AttnProcessor, AttnProcessor2_0

    with torch.device("meta"):
        unet = UNet2DConditionModel(
            sample_size=64,
            in_channels=4,
            out_channels=4,
            down_block_types=("CrossAttnDownBlock2D",) * 3 + ("DownBlock2D",),
            up_block_types=("UpBlock2D",) + ("CrossAttnUpBlock2D",) * 3,
            block_out_channels=(320, 640, 1280, 1280),
            layers_per_block=2,
            cross_attention_dim=768,
            attention_head_dim=8,
        )
    target = unet.down_blocks[2].attentions[0].transformer_blocks[0].attn2
    target.to_empty(device="cpu")
    generator = torch.Generator().manual_seed(19)
    with torch.no_grad():
        for param in target.parameters():
            param.copy_(torch.randn(param.shape, generator=generator) * 0.01)
    hidden = torch.randn((2, 256, 1280), generator=generator)
    context = torch.randn((2, 77, 768), generator=generator)
    target.set_processor(AttnProcessor2_0())

    with torch.no_grad():
        target.set_processor(AttnProcessor())
        expected_out = target(hidden, encoder_hidden_states=context)
        target.set_processor(AttnProcessor2_0())

        with CaptureHooks(unet) as cap, DaamAccumulator(unet, len(REEF_TOKENS)) as daam:
            assert len(cap.attention) == 5
            assert len(daam.sums) == 16
            actual_out = target(hidden, encoder_hidden_states=context)
            path = "down_blocks.2.attentions.0.transformer_blocks.0.attn2"
            assert len(cap.attention[path]) == 1
            assert daam.sums[path] is not None
            assert daam.sums[path].shape == (target.heads, len(REEF_TOKENS), 16, 16)
            np.testing.assert_allclose(
                daam.sums[path].mean(axis=0),
                cap.attention[path][0][: len(REEF_TOKENS)],
                rtol=1e-6,
                atol=1e-6,
            )
        torch.testing.assert_close(actual_out, expected_out, rtol=0, atol=0)
    assert isinstance(target.processor, AttnProcessor2_0)
    assert not unet._forward_hooks and not unet._forward_pre_hooks


def test_pack_slabs_layout_and_expected_views() -> None:
    assert SLABS_PACKED_SHAPE == (468, 64)
    assert SLAB_OFFSETS["latent"] == 0
    assert SLAB_OFFSETS["conv_in"] == 4096
    assert SLAB_OFFSETS["mid"] == 14976
    assert SLAB_OFFSETS["conv_out"] == 25856
    assert SLAB_OFFSETS["conv_out"] + 64 * 64 == 468 * 64 == 29952

    rng = np.random.default_rng(7)
    maps = {
        spec["name"]: rng.normal(size=(spec["res"], spec["res"])).astype(np.float32)
        for spec in SLABS
    }
    packed = pack_slabs(maps)
    assert packed.shape == (468, 64)
    assert packed.dtype == np.float32
    flat = packed.reshape(-1)
    for spec in SLABS:
        start = SLAB_OFFSETS[spec["name"]]
        res = spec["res"]
        np.testing.assert_array_equal(flat[start : start + res * res].reshape(res, res), maps[spec["name"]])

    stream = LiveDiffusionStream(valid_tokens=len(REEF_TOKENS), words=REEF_WORDS, include_slabs=True)
    views = stream.expected_views()
    assert "slabs_packed" in views
    assert "slab_stats" in views


def test_live_stream_republish_after_inference_mode_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("caliper")
    caliper_dir = tmp_path / "caliper-inf"
    caliper_dir.mkdir()
    monkeypatch.setenv("CALIPER_DATA_DIR", str(caliper_dir))
    monkeypatch.setenv("CALIPER_SESSION", "0")
    monkeypatch.delenv("CALIPER_NETIO", raising=False)
    monkeypatch.delenv("CALIPER_TEST_NO_WINDOW", raising=False)

    rng = np.random.default_rng(17)
    slab_maps, slab_ch, attention, x0_128, x0_512, daam_words, daam_tokens, word_indices = _synthetic_eval_payload(
        1, rng
    )
    with LiveDiffusionStream(
        valid_tokens=len(REEF_TOKENS),
        words=REEF_WORDS,
        include_slabs=True,
        include_attention=True,
        include_daam=True,
        wait_viewer=0.0,
    ) as stream:
        with torch.inference_mode():
            stream.publish_evaluation(
                1,
                inference_step=1,
                timestep=981,
                startup_correction=False,
                x0_128=x0_128,
                x0_512=x0_512,
                slab_maps=slab_maps,
                slab_channel_stats=slab_ch,
                attention=attention,
                daam_words_3d=daam_words,
                daam_tokens_3d=daam_tokens,
                daam_word_indices=word_indices,
            )
        # Simulates _hold_after_finish running after torch.inference_mode() exits in capture.py.
        stream._republish_last_snapshots()


def test_holder_device_and_scope_selection_and_enter_ordering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool_calls: list[torch.device] = []
    sentinel_scope = object()

    def fake_cuda_pool(device: torch.device):
        pool_calls.append(device)
        return sentinel_scope

    fake_caliper_with_pool = SimpleNamespace(_programs=SimpleNamespace(_cuda_pool=fake_cuda_pool))
    fake_caliper_no_pool = SimpleNamespace(_programs=SimpleNamespace())

    def make_fake_torch(*, cuda: bool, mps: bool):
        return SimpleNamespace(
            device=torch.device,
            cuda=SimpleNamespace(is_available=lambda: cuda),
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
        )

    # Linux CUDA with _cuda_pool available selects cuda and enters _cuda_pool(cuda).
    dev, scope = _holder_device_and_scope(
        fake_caliper_with_pool,
        make_fake_torch(cuda=True, mps=False),
        platform="linux",
    )
    assert dev == torch.device("cuda")
    assert scope is sentinel_scope
    assert pool_calls == [torch.device("cuda")]

    # macOS MPS never calls _cuda_pool and keeps mps + nullcontext().
    pool_calls.clear()
    dev, scope = _holder_device_and_scope(
        fake_caliper_with_pool,
        make_fake_torch(cuda=True, mps=True),
        platform="darwin",
    )
    assert dev == torch.device("mps")
    assert isinstance(scope, nullcontext)
    assert pool_calls == []

    # Pre-#407 Caliper (missing _cuda_pool) falls back cleanly to cpu + nullcontext().
    dev, scope = _holder_device_and_scope(
        fake_caliper_no_pool,
        make_fake_torch(cuda=True, mps=False),
        platform="linux",
    )
    assert dev == torch.device("cpu")
    assert isinstance(scope, nullcontext)

    # No GPU available falls back cleanly to cpu + nullcontext() without calling _cuda_pool.
    dev, scope = _holder_device_and_scope(
        fake_caliper_with_pool,
        make_fake_torch(cuda=False, mps=False),
        platform="linux",
    )
    assert dev == torch.device("cpu")
    assert isinstance(scope, nullcontext)
    assert pool_calls == []

    # Verify LiveDiffusionStream.__enter__ enters _cuda_pool strictly around the 5 holder allocations
    # and exits before caliper.watch() and pre_offer().
    caliper = pytest.importorskip("caliper")
    caliper_dir = tmp_path / "caliper-mock-cuda"
    caliper_dir.mkdir()
    monkeypatch.setenv("CALIPER_DATA_DIR", str(caliper_dir))
    monkeypatch.setenv("CALIPER_SESSION", "0")
    monkeypatch.delenv("CALIPER_NETIO", raising=False)
    monkeypatch.delenv("CALIPER_TEST_NO_WINDOW", raising=False)

    events: list[tuple] = []
    in_pool = False

    @contextmanager
    def tracked_pool(device: torch.device):
        nonlocal in_pool
        events.append(("pool_enter", device))
        in_pool = True
        try:
            yield
        finally:
            in_pool = False
            events.append(("pool_exit", device))

    real_zeros = torch.zeros
    real_watch = caliper.watch
    real_pre_offer = LiveDiffusionStream.pre_offer

    def fake_zeros(shape, *args, dtype=None, device=None, **kwargs):
        if device == torch.device("cuda"):
            events.append(("alloc", tuple(shape), dtype, device, in_pool))
            return real_zeros(shape, *args, dtype=dtype, device="cpu", **kwargs)
        return real_zeros(shape, *args, dtype=dtype, device=device, **kwargs)

    def tracked_watch(*args, **kwargs):
        events.append(("watch", in_pool))
        return real_watch(*args, **kwargs)

    def tracked_pre_offer(self):
        events.append(("pre_offer", in_pool))
        return real_pre_offer(self)

    import caliper_diffusion.live_stream as live_stream_mod

    monkeypatch.setattr(live_stream_mod.sys, "platform", "linux")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(caliper._programs, "_cuda_pool", tracked_pool, raising=False)
    monkeypatch.setattr(torch, "zeros", fake_zeros)
    monkeypatch.setattr(caliper, "watch", tracked_watch)
    monkeypatch.setattr(LiveDiffusionStream, "pre_offer", tracked_pre_offer)

    with LiveDiffusionStream(
        valid_tokens=len(REEF_TOKENS),
        words=REEF_WORDS,
        include_slabs=True,
        include_daam=True,
        wait_viewer=0.0,
    ) as stream:
        assert stream._holder is not None
        assert tuple(stream._holder.slabs_packed.shape) == (468, 64)
        assert stream._holder.slabs_packed.dtype == torch.float32
        assert tuple(stream._holder.slab_stats.shape) == (18, 6)
        assert stream._holder.slab_stats.dtype == torch.float32
        assert tuple(stream._holder.daam_words.shape) == (448, 64)
        assert stream._holder.daam_words.dtype == torch.float32
        assert tuple(stream._holder.daam_ranges.shape) == (7, 3)
        assert stream._holder.daam_ranges.dtype == torch.float32
        assert tuple(stream._holder.x0_full.shape) == (512, 512, 4)
        assert stream._holder.x0_full.dtype == torch.uint8
        assert bool((stream._holder.x0_full[..., 3] == 255).all())
        assert bool((stream._holder.x0_full[..., :3] == 0).all())

    assert events == [
        ("pool_enter", torch.device("cuda")),
        ("alloc", (468, 64), torch.float32, torch.device("cuda"), True),
        ("alloc", (18, 6), torch.float32, torch.device("cuda"), True),
        ("alloc", (448, 64), torch.float32, torch.device("cuda"), True),
        ("alloc", (7, 3), torch.float32, torch.device("cuda"), True),
        ("alloc", (512, 512, 4), torch.uint8, torch.device("cuda"), True),
        ("pool_exit", torch.device("cuda")),
        ("watch", False),
        ("pre_offer", False),
    ]


def test_wait_viewer_warms_waiting_programs_once_without_spinning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    caliper = pytest.importorskip("caliper")
    caliper_dir = tmp_path / "caliper-wait-warm"
    caliper_dir.mkdir()
    monkeypatch.setenv("CALIPER_DATA_DIR", str(caliper_dir))
    monkeypatch.setenv("CALIPER_SESSION", "0")
    monkeypatch.delenv("CALIPER_NETIO", raising=False)
    monkeypatch.delenv("CALIPER_TEST_NO_WINDOW", raising=False)

    states = ["waiting"]
    step_calls: list[int] = []
    warmup_calls = 0

    def fake_step(step_index: int) -> None:
        step_calls.append(step_index)
        states[:] = ["running"]

    stream = LiveDiffusionStream(
        valid_tokens=len(REEF_TOKENS),
        words=REEF_WORDS,
        include_slabs=False,
        include_attention=False,
        include_daam=False,
        wait_viewer=2.5,
    )
    monkeypatch.setattr(stream, "_viewer_attached", lambda: True)
    monkeypatch.setattr(stream, "_subscription_count", lambda: 1)
    monkeypatch.setattr(stream, "_installed_program_states", lambda: list(states))
    monkeypatch.setattr(caliper._programs, "ACTIVE", True, raising=False)
    monkeypatch.setattr(caliper, "step", fake_step)

    orig_warmup = LiveDiffusionStream._warmup_programs

    def tracked_warmup(self) -> None:
        nonlocal warmup_calls
        warmup_calls += 1
        orig_warmup(self)

    monkeypatch.setattr(LiveDiffusionStream, "_warmup_programs", tracked_warmup)

    started = time.monotonic()
    with stream:
        elapsed = time.monotonic() - started

    assert warmup_calls == 1
    assert step_calls == [0]
    assert states == ["running"]
    assert elapsed < 1.0, f"wait_viewer spun instead of exiting promptly after warmup: {elapsed:.2f}s"


def test_live_stream_linux_cuda_pool_and_vulkan_pieces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if sys.platform != "linux" or not torch.cuda.is_available():
        pytest.skip("Requires Linux with CUDA")
    caliper = pytest.importorskip("caliper")
    producer = pytest.importorskip("caliper._producer")
    if not callable(getattr(producer, "cuda_generation", None)):
        pytest.skip("Requires caliper._producer.cuda_generation")

    from caliper_diffusion.app import INSTRUMENTS_DIR, PIECES_DIR

    caliper_dir = tmp_path / "caliper-cuda-pool"
    caliper_dir.mkdir()
    monkeypatch.setenv("CALIPER_DATA_DIR", str(caliper_dir))
    monkeypatch.setenv("CALIPER_SESSION", "0")
    monkeypatch.delenv("CALIPER_NETIO", raising=False)
    monkeypatch.delenv("CALIPER_TEST_NO_WINDOW", raising=False)

    expected_buffers = {
        "slabs_packed": ((468, 64), torch.float32),
        "slab_stats": ((18, 6), torch.float32),
        "daam_words": ((448, 64), torch.float32),
        "daam_ranges": ((7, 3), torch.float32),
        "x0_full": ((512, 512, 4), torch.uint8),
    }
    piece_specs = (
        ("unet", "unet_slabs"),
        ("word_attribution", "word_attribution_layers"),
    )

    with LiveDiffusionStream(
        valid_tokens=11,
        words=["a", "coral", "reef", "underwater", "photograph", "soft", "light"],
        include_slabs=True,
        include_daam=True,
        wait_viewer=0.0,
    ) as stream:
        assert stream._holder is not None
        initial_identity: dict[str, tuple[int, int]] = {}
        for name, (shape, dtype) in expected_buffers.items():
            buf = getattr(stream._holder, name)
            assert buf.is_cuda, f"{name} is not on CUDA: {buf.device}"
            assert buf.is_contiguous(), f"{name} is not contiguous"
            assert tuple(buf.shape) == shape
            assert buf.dtype == dtype
            gen = int(producer.cuda_generation(buf))
            assert gen > 0, f"{name} expected positive CUDA pool generation, got {gen}"
            initial_identity[name] = (buf.data_ptr(), gen)
        assert bool((stream._holder.x0_full[..., 3] == 255).all())

        for folder, pid in piece_specs:
            blueprint = tomllib.loads(
                (INSTRUMENTS_DIR / folder / f"{folder}.blueprint.toml").read_text(encoding="utf-8")
            )
            prog_cfg = next(prog for prog in blueprint["program"] if prog["id"] == pid)
            piece_dir = PIECES_DIR / pid / str(prog_cfg["piece"]["version"])
            manifest = tomllib.loads((piece_dir / "piece.toml").read_text(encoding="utf-8"))
            derive_src = (piece_dir / "derive.wgsl").read_text(encoding="utf-8")
            installed = caliper._programs.install_piece(
                pid,
                piece=prog_cfg["piece"],
                manifest=manifest,
                bind=prog_cfg["bind"],
                params=prog_cfg.get("params"),
                panel=prog_cfg.get("panel"),
                derive=derive_src,
            )
            assert installed["state"] == "compiled", installed
            assert installed.get("error") is None, installed

        rng = np.random.default_rng(2026)
        for step in (1, 2):
            slab_maps, slab_ch, attention, x0_128, x0_512, daam_words, daam_tokens, word_indices = (
                _synthetic_eval_payload(step, rng)
            )
            stream.publish_evaluation(
                step,
                inference_step=1,
                timestep=981 - (step - 1) * 20,
                startup_correction=(step == 2),
                x0_128=x0_128,
                x0_512=x0_512,
                slab_maps=slab_maps,
                slab_channel_stats=slab_ch,
                attention=attention,
                daam_words_3d=daam_words,
                daam_tokens_3d=daam_tokens,
                daam_word_indices=word_indices,
            )
            for name, (ptr, gen) in initial_identity.items():
                buf = getattr(stream._holder, name)
                assert buf.data_ptr() == ptr, f"{name} data_ptr changed at step {step}"
                assert int(producer.cuda_generation(buf)) == gen, (
                    f"{name} cuda_generation changed at step {step}"
                )

        statuses = {item["id"]: item for item in caliper._programs.status()}
        for _, pid in piece_specs:
            status = statuses[pid]
            assert status["state"] == "running", status
            assert status["last_step"] == 2, status
            assert status["runs"] >= 2, status
            assert status.get("error") is None, status
            assert int(status.get("failed_passes") or 0) == 0, status
