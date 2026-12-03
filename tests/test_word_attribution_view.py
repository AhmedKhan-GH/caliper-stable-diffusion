"""Offline and hidden-Caliper tests for the 3-D Word Attribution (DAAM) pieces and blueprint."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import time
import tomllib

import numpy as np
from PIL import Image
import pytest

from caliper_diffusion.app import (
    INSTRUMENTS_DIR,
    PIECES_DIR,
    WORD_ATTRIBUTION_BLUEPRINT_PATH,
    WORD_ATTRIBUTION_INSTRUMENT_DIR,
    CaliperAppSession,
    UnetAppError,
    assert_clean_blueprint_check,
    check_blueprint,
    discover_pieces,
    load_instrument,
    load_piece_payload,
    register_workspace_pieces,
    wait_for_draw_running,
)
from caliper_diffusion.live_stream import LiveDiffusionStream

_WORDS = (
    {"index": 1, "text": "a"},
    {"index": 2, "text": "coral"},
    {"index": 3, "text": "reef"},
    {"index": 5, "text": "underwater"},
    {"index": 6, "text": "photograph"},
    {"index": 8, "text": "soft"},
    {"index": 9, "text": "light"},
)
_WORD_INDICES = [w["index"] for w in _WORDS]

# Distinct spatial centers (row_frac, col_frac) per word so each synthetic layer lands in a distinct region.
_WORD_CENTERS = (
    (0.50, 0.50),  # a
    (0.72, 0.34),  # coral (lower-left reef)
    (0.65, 0.60),  # reef (lower-right reef)
    (0.38, 0.28),  # underwater (mid-upper water)
    (0.52, 0.52),  # photograph (full frame)
    (0.24, 0.66),  # soft (upper-right glow)
    (0.18, 0.50),  # light (top sunlit water)
)


def _find_caliper_bin() -> Path | None:
    env_bin = os.environ.get("CALIPER_BIN")
    if env_bin:
        candidate = Path(env_bin)
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    found = shutil.which("caliper")
    if found:
        candidate = Path(found)
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


def _synthetic_daam_evaluation(
    rng: np.random.Generator,
    evaluation: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32) / 63.0
    progress = evaluation / 51.0
    daam_words = np.zeros((7, 64, 64), dtype=np.float32)
    for w, (cy, cx) in enumerate(_WORD_CENTERS):
        drift_x = cx + 0.05 * np.sin(evaluation * 0.12 + w * 0.7)
        drift_y = cy + 0.04 * np.cos(evaluation * 0.09 + w * 0.5)
        sigma = 0.025 + 0.008 * (w % 3)
        blob = np.exp(-((xx - drift_x) ** 2 + (yy - drift_y) ** 2) / (2.0 * sigma))
        amp = (0.6 + 0.25 * w) * (0.4 + 1.8 * progress)
        noise = rng.uniform(0.0, 0.08 * amp, size=(64, 64)).astype(np.float32)
        daam_words[w] = np.maximum(0.01, blob * amp + noise).astype(np.float32)

    gy, gx = np.mgrid[0:128, 0:128].astype(np.float32) / 127.0
    x0_128 = np.zeros((128, 128, 3), dtype=np.uint8)
    coral_mask = np.exp(-((gx - 0.35) ** 2 + (gy - 0.72) ** 2) / 0.06)
    sun_mask = np.exp(-((gx - 0.50) ** 2 + (gy - 0.16) ** 2) / 0.07)
    r = 18.0 + 215.0 * coral_mask * progress + 120.0 * sun_mask
    g = 75.0 + 115.0 * (1.0 - gy) + 95.0 * sun_mask + 45.0 * coral_mask
    b = 110.0 + 125.0 * (1.0 - gy * 0.7) + 40.0 * sun_mask
    x0_128[..., 0] = np.clip(r, 0, 255).astype(np.uint8)
    x0_128[..., 1] = np.clip(g, 0, 255).astype(np.uint8)
    x0_128[..., 2] = np.clip(b, 0, 255).astype(np.uint8)
    x0_512 = np.repeat(np.repeat(x0_128, 4, axis=0), 4, axis=1)
    return daam_words, x0_128, x0_512


def test_word_attribution_pieces_and_instrument_manifests_contract() -> None:
    pieces = discover_pieces(PIECES_DIR)
    names = [p.parent.name for p in pieces]
    assert "word_attribution_layers" in names
    assert "word_attribution_stage" in names

    layers_payload = load_piece_payload(PIECES_DIR / "word_attribution_layers" / "1")
    assert layers_payload["name"] == "word_attribution_layers"
    assert layers_payload["version"] == 1
    assert set(layers_payload["imports"]) == {"camera@1", "colormap@1", "pick@1"}
    assert [inp["name"] for inp in layers_payload["inputs"]] == ["daam_words", "daam_ranges", "x0_full"]
    assert [inp["dtype"] for inp in layers_payload["inputs"]] == ["f32", "f32", "u8"]
    assert [p["name"] for p in layers_payload["params"]] == ["focus_word", "hovered_word"]
    assert layers_payload["draw"]["camera"] == "orbit"
    assert layers_payload["draw"]["pick"] == {"resource": "word_items", "fields": ["index"]}
    assert "derive" in layers_payload["files"]
    assert "draw" in layers_payload["files"]

    stage_payload = load_piece_payload(PIECES_DIR / "word_attribution_stage" / "1")
    assert stage_payload["name"] == "word_attribution_stage"
    assert stage_payload["version"] == 1
    assert "ui" in stage_payload["files"]
    ui_source = stage_payload["files"]["ui"]
    assert ui_source.startswith("--!strict")
    assert "component_kit" not in ui_source
    assert "Where does each word of the prompt land in the image?" in ui_source
    assert "All 7 Words" in ui_source
    assert "Follow Live" in ui_source

    manifest = tomllib.loads(
        (WORD_ATTRIBUTION_INSTRUMENT_DIR / "word_attribution.caliper.toml").read_text(encoding="utf-8")
    )
    assert manifest["instrument"]["kind"] == "blueprint"
    assert manifest["instrument"]["blueprint"] == "word_attribution.blueprint.toml"

    bp = tomllib.loads(WORD_ATTRIBUTION_BLUEPRINT_PATH.read_text(encoding="utf-8"))
    assert bp["caliper_blueprint"] == 4
    assert [src["id"] for src in bp["source"]] == ["daam_ranges", "eval_meta"]
    assert [st["id"] for st in bp["state"]] == ["focus_word", "hovered_word"]
    assert len(bp["panel"]) == 1
    assert bp["panel"][0]["id"] == "word_attribution"
    assert bp["panel"][0]["primitive"] == "ui"
    assert bp["panel"][0]["title"] == "Word Attribution"
    assert [prog["id"] for prog in bp["program"]] == ["word_attribution_layers", "word_attribution_stage"]


def test_load_instrument_rejects_unknown_view() -> None:
    class _DummyClient:
        def call(self, *_args, **_kwargs):
            raise AssertionError("Should not invoke client for unknown view")

    with pytest.raises(UnetAppError, match="Unknown instrument view"):
        load_instrument(_DummyClient(), view="nonexistent")  # type: ignore[arg-type]


def test_word_attribution_view_offline_51_step_synthetic_hidden_caliper(tmp_path: Path) -> None:
    caliper_bin = _find_caliper_bin()
    if caliper_bin is None:
        pytest.skip("Caliper binary not available in workspace or CALIPER_BIN")

    rng = np.random.default_rng(42)
    workspace = tmp_path / "workspace"
    data_dir = tmp_path / "data"

    with LiveDiffusionStream(
        valid_tokens=11,
        words=_WORDS,
        include_slabs=False,
        include_attention=False,
        include_daam=True,
        wait_viewer=0.0,
    ) as stream:
        assert stream.server is not None
        with CaliperAppSession(
            caliper_bin,
            workspace_dir=workspace,
            data_dir=data_dir,
            live_url=stream.server.url,
            instruments_dirs=(INSTRUMENTS_DIR,),
            window_size="1440x900",
        ) as session:
            assert session.client is not None
            hashes = register_workspace_pieces(session.client, workspace, PIECES_DIR)
            assert set(hashes) >= {"word_attribution_layers", "word_attribution_stage"}

            load_instrument(session.client, view="word_attribution", piece_hashes=hashes)

            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if stream._viewer_attached() and stream._installed_program_states():
                    break
                time.sleep(0.05)
            assert stream._viewer_attached()
            stream._warmup_programs()

            for eval_idx in range(1, 52):
                daam_words, x0_128, x0_512 = _synthetic_daam_evaluation(rng, eval_idx)
                stream.publish_evaluation(
                    eval_idx,
                    inference_step=1 if eval_idx <= 2 else eval_idx - 1,
                    timestep=max(1, 981 - (eval_idx - 1) * 20),
                    startup_correction=(eval_idx == 2),
                    x0_128=x0_128,
                    x0_512=x0_512,
                    daam_words_3d=daam_words,
                    daam_word_indices=_WORD_INDICES,
                )
                time.sleep(0.01)

            status = wait_for_draw_running(
                session.client,
                "word_attribution_layers",
                min_resource_step=51,
                timeout=15.0,
            )
            draw = status["draw"]
            assert draw["draws"] == 6
            assert draw["instances"] == 30
            assert draw["error"] is None
            assert draw["warning"] is None

            # Every captured evaluation has a resource version, including the first one.
            for resource in ('word_items', 'daam_maps', 'daam_meta', 'base_image'):
                for evaluation in range(1, 52):
                    kept = session.client.call(
                        "program.read", id="word_attribution_layers", resource=resource,
                        step=evaluation, count=1,
                    )
                    assert kept["step"] == evaluation, (resource, evaluation, kept)

            for step in (1, 10, 26, 51):
                session.client.call("cursor.set", step=step)
                report_step = check_blueprint(session.client, width=1440, height=900, reveal=True)
                assert_clean_blueprint_check(report_step, max_frame_ms=16.0)
            session.client.call("cursor.set", live=True)

            # 1. Full 7-layer stack overview (focus_word = -1.0).
            report_stack = check_blueprint(session.client, width=1440, height=900, reveal=True)
            assert_clean_blueprint_check(report_stack, max_frame_ms=16.0)

            # 2. Pinned "coral" (focus_word = 1.0).
            session.client.call("state.set", id="focus_word", value=1.0)
            time.sleep(0.2)
            report_coral = check_blueprint(session.client, width=1440, height=900, reveal=True)
            assert_clean_blueprint_check(report_coral, max_frame_ms=16.0)

            # 3. Fractional continuous drag halfway between "coral" and "reef" (focus_word = 1.5).
            session.client.call("state.set", id="focus_word", value=1.5)
            time.sleep(0.2)
            report_drag = check_blueprint(session.client, width=1440, height=900, reveal=True)
            assert_clean_blueprint_check(report_drag, max_frame_ms=16.0)

            # 4. Scrubbed evaluation 20 (shows Follow Live + All 7 Words).
            session.client.call("cursor.set", step=20)
            time.sleep(0.2)
            report_scrub = check_blueprint(session.client, width=1440, height=900, reveal=True)
            assert_clean_blueprint_check(report_scrub, max_frame_ms=16.0)

            session.client.call("cursor.set", live=True)
            session.client.call("state.set", id="focus_word", value=-1.0)
            time.sleep(0.15)

            shot = session.capture(tmp_path / "word-attribution-synthetic.png")
            assert shot.is_file()
            with Image.open(shot) as im:
                assert im.size[0] >= 1440 and im.size[1] >= 900
                arr = np.asarray(im)
                assert arr.std() > 10.0
