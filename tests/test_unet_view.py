"""Offline and hidden-Caliper tests for the 3-D U-Net pieces, blueprint, and app helpers."""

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
    UNET_BLUEPRINT_PATH,
    UNET_INSTRUMENT_DIR,
    CaliperAppSession,
    UnetAppError,
    assert_clean_blueprint_check,
    check_blueprint,
    discover_pieces,
    load_piece_payload,
    open_unet_blueprint,
    register_workspace_pieces,
    render_blueprint_with_hashes,
    wait_for_draw_running,
)
from caliper_diffusion.architecture import SLABS
from caliper_diffusion.live_stream import LiveDiffusionStream

_DEFAULT_WORDS = (
    {"index": 1, "text": "a"},
    {"index": 2, "text": "coral"},
    {"index": 3, "text": "reef"},
    {"index": 5, "text": "underwater"},
    {"index": 6, "text": "photograph"},
    {"index": 8, "text": "soft"},
    {"index": 9, "text": "light"},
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


def _synthetic_evaluation(
    rng: np.random.Generator,
    evaluation: int,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    slab_maps: dict[str, np.ndarray] = {}
    noise_scale = max(0.05, 0.8 * (1.0 - evaluation / 51.0))
    for idx, spec in enumerate(SLABS):
        res = int(spec["res"])
        yy, xx = np.mgrid[0:res, 0:res].astype(np.float32) / max(res - 1, 1)
        cx = 0.5 + 0.20 * np.sin(evaluation * 0.14 + idx * 0.35)
        cy = 0.5 + 0.20 * np.cos(evaluation * 0.11 + idx * 0.42)
        scale = 1.0 if int(spec["ch"]) == 4 else (4.0 + 2.8 * idx)
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) * (6.0 + 0.25 * idx)) * scale
        slab_maps[spec["name"]] = np.maximum(
            0.05, blob + 0.3 * scale + rng.normal(0.0, noise_scale, size=(res, res))
        ).astype(np.float32)

    yy, xx = np.mgrid[0:128, 0:128]
    x0_128 = np.zeros((128, 128, 3), dtype=np.uint8)
    x0_128[..., 0] = np.clip(30 + xx * 1.4, 0, 255).astype(np.uint8)
    x0_128[..., 1] = np.clip(80 + yy * 1.0, 0, 255).astype(np.uint8)
    x0_128[..., 2] = np.clip(140 + (127 - yy) * 0.7, 0, 255).astype(np.uint8)
    x0_512 = np.repeat(np.repeat(x0_128, 4, axis=0), 4, axis=1)
    return slab_maps, x0_128, x0_512


def test_unet_pieces_and_instrument_manifests_contract() -> None:
    pieces = discover_pieces(PIECES_DIR)
    names = [p.parent.name for p in pieces]
    assert "unet_slabs" in names
    assert "unet_stage" in names

    slabs_payload = load_piece_payload(PIECES_DIR / "unet_slabs" / "1")
    assert slabs_payload["name"] == "unet_slabs"
    assert slabs_payload["version"] == 1
    assert set(slabs_payload["imports"]) == {"camera@1", "colormap@1", "pick@1"}
    assert [inp["name"] for inp in slabs_payload["inputs"]] == ["slabs_packed", "slab_stats"]
    assert [p["name"] for p in slabs_payload["params"]] == ["selected_slab", "hovered_slab", "explode"]
    assert slabs_payload["draw"]["camera"] == "orbit"
    assert slabs_payload["draw"]["pick"] == {"resource": "slab_items", "fields": ["index"]}
    assert "derive" in slabs_payload["files"]
    assert "draw" in slabs_payload["files"]

    stage_payload = load_piece_payload(PIECES_DIR / "unet_stage" / "1")
    assert stage_payload["name"] == "unet_stage"
    assert stage_payload["version"] == 1
    assert "ui" in stage_payload["files"]
    ui_source = stage_payload["files"]["ui"]
    assert ui_source.startswith("--!strict")
    assert "component_kit" not in ui_source
    assert "Top prompt cross-attention" not in ui_source
    assert 'ui.slider("Explode"' not in ui_source
    assert "Channel L2 norm" in ui_source
    assert "Follow Live" in ui_source

    manifest = tomllib.loads((UNET_INSTRUMENT_DIR / "unet.caliper.toml").read_text(encoding="utf-8"))
    assert manifest["instrument"]["kind"] == "blueprint"
    assert manifest["instrument"]["blueprint"] == "unet.blueprint.toml"

    bp = tomllib.loads(UNET_BLUEPRINT_PATH.read_text(encoding="utf-8"))
    assert bp["caliper_blueprint"] == 4
    assert [src["id"] for src in bp["source"]] == ["slabs_packed", "slab_stats", "x0", "eval_meta"]
    assert [st["id"] for st in bp["state"]] == ["selected_slab", "hovered_slab"]
    assert len(bp["panel"]) == 1
    assert bp["panel"][0]["id"] == "unet"
    assert bp["panel"][0]["primitive"] == "ui"
    assert bp["panel"][0]["title"] == "Model 3D"
    assert set(bp["panel"][0]["bind"]) == {"slabs_packed", "slab_stats", "x0", "eval_meta"}
    assert [prog["id"] for prog in bp["program"]] == ["unet_slabs", "unet_stage"]


def test_render_blueprint_with_hashes_updates_only_matching_pins() -> None:
    sample = (
        'piece = { from = "workspace", hash = "sha256:' + "0" * 64 + '", name = "unet_slabs", version = 1 }\n'
        'piece = { from = "workspace", hash = "sha256:' + "1" * 64 + '", name = "unet_stage", version = 1 }\n'
    )
    h1 = "sha256:" + "a" * 64
    h2 = "sha256:" + "b" * 64
    rendered = render_blueprint_with_hashes(sample, {"unet_slabs": h1, "unet_stage": h2})
    assert h1 in rendered
    assert h2 in rendered
    assert "0" * 64 not in rendered


def test_assert_clean_blueprint_check_rejects_bad_reports() -> None:
    good = {
        "ok": True,
        "total_frame_ms": 2.4,
        "runtime_errors": [],
        "lint": [],
        "nan_values": [],
        "clipped_text": [],
        "overlapping_text": [],
        "missing_sources": [],
        "empty_sources": [],
    }
    assert_clean_blueprint_check(good)

    with pytest.raises(UnetAppError, match="clipped_text"):
        assert_clean_blueprint_check({**good, "clipped_text": ["unet: clipped"]})

    with pytest.raises(UnetAppError, match="total_frame_ms"):
        assert_clean_blueprint_check({**good, "total_frame_ms": 18.5})


def test_unet_view_offline_51_step_synthetic_hidden_caliper(tmp_path: Path) -> None:
    caliper_bin = _find_caliper_bin()
    if caliper_bin is None:
        pytest.skip("Caliper binary not available in workspace or CALIPER_BIN")

    rng = np.random.default_rng(42)
    workspace = tmp_path / "workspace"
    data_dir = tmp_path / "data"

    with LiveDiffusionStream(
        valid_tokens=12,
        words=_DEFAULT_WORDS,
        include_slabs=True,
        include_attention=False,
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
            assert set(hashes) >= {"unet_slabs", "unet_stage"}

            open_unet_blueprint(session.client, UNET_BLUEPRINT_PATH, piece_hashes=hashes)

            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if stream._viewer_attached() and stream._installed_program_states():
                    break
                time.sleep(0.05)
            assert stream._viewer_attached()
            stream._warmup_programs()

            for eval_idx in range(1, 52):
                slab_maps, x0_128, x0_512 = _synthetic_evaluation(rng, eval_idx)
                stream.publish_evaluation(
                    eval_idx,
                    inference_step=1 if eval_idx <= 2 else eval_idx - 1,
                    timestep=max(1, 981 - (eval_idx - 1) * 20),
                    startup_correction=(eval_idx == 2),
                    x0_128=x0_128,
                    x0_512=x0_512,
                    slab_maps=slab_maps,
                )
                time.sleep(0.01)

            status = wait_for_draw_running(session.client, "unet_slabs", min_resource_step=51, timeout=15.0)
            draw = status["draw"]
            assert draw["draws"] == 3
            assert draw["instances"] == 48
            assert draw["error"] is None
            assert draw["warning"] is None

            # Every captured evaluation has a resource version, including the first one.
            for resource in ('slab_items', 'slab_values', 'slab_meta'):
                for evaluation in range(1, 52):
                    kept = session.client.call(
                        "program.read", id="unet_slabs", resource=resource,
                        step=evaluation, count=1,
                    )
                    assert kept["step"] == evaluation, (resource, evaluation, kept)

            for step in (1, 10, 26, 51):
                session.client.call("cursor.set", step=step)
                report_step = check_blueprint(session.client, width=1440, height=900, reveal=True)
                assert_clean_blueprint_check(report_step, max_frame_ms=16.0)
            session.client.call("cursor.set", live=True)

            report = check_blueprint(session.client, width=1440, height=900, reveal=True)
            assert_clean_blueprint_check(report, max_frame_ms=16.0)

            # Pin down1 (index 4) and down2 (index 6) and re-verify clean check.
            for slab_idx in (4, 6):
                session.client.call("state.set", id="selected_slab", value=slab_idx)
                time.sleep(0.25)
                report_pinned = check_blueprint(session.client, width=1440, height=900, reveal=True)
                assert_clean_blueprint_check(report_pinned, max_frame_ms=16.0)

            # Scrub cursor backward (showing Follow Live + Clear Pin) and back to live.
            session.client.call("cursor.set", step=15)
            time.sleep(0.15)
            report_scrub = check_blueprint(session.client, width=1440, height=900, reveal=True)
            assert_clean_blueprint_check(report_scrub, max_frame_ms=16.0)
            session.client.call("cursor.set", live=True)

            shot = session.capture(tmp_path / "unet-synthetic.png")
            assert shot.is_file()
            with Image.open(shot) as im:
                assert im.size[0] >= 1440 and im.size[1] >= 900
                arr = np.asarray(im)
                assert arr.std() > 10.0
