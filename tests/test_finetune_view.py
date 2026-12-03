"""Offline and hidden-Caliper tests for the side-by-side Fine-Tune & Fork view."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import tomllib

import numpy as np
from PIL import Image
import pytest

from caliper_diffusion.app import (
    FINETUNE_BLUEPRINT_PATH,
    FINETUNE_INSTRUMENT_DIR,
    INSTRUMENTS_DIR,
    PIECES_DIR,
    CaliperAppSession,
    UnetAppError,
    assert_clean_blueprint_check,
    check_blueprint,
    discover_pieces,
    load_instrument,
    load_piece_payload,
    register_workspace_pieces,
    render_finetune_blueprint,
    set_finetune_step,
    start_finetune_replay_runs,
    wait_for_ui_frames,
)
from caliper_diffusion.finetune import LEARNING_RATE
from caliper_diffusion.hosted_finetune import HostedFinetuneController
from caliper_diffusion.replay_finetune import (
    build_synthetic_run,
    load_recorded_run,
    make_synthetic_sample,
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


def test_finetune_piece_and_instrument_manifests_contract() -> None:
    pieces = discover_pieces(PIECES_DIR)
    names = [p.parent.name for p in pieces]
    assert "finetune_stage" in names

    stage_payload = load_piece_payload(PIECES_DIR / "finetune_stage" / "1")
    assert stage_payload["name"] == "finetune_stage"
    assert stage_payload["version"] == 1
    assert stage_payload["ui"]["frame_ms"] == 16
    assert "ui" in stage_payload["files"]
    ui_source = stage_payload["files"]["ui"]
    assert ui_source.startswith("--!strict")
    assert "component_kit" not in ui_source
    assert "What did the fork change in what the model draws?" in ui_source
    assert "Follow Latest" in ui_source
    assert "run.fork" in ui_source

    manifest = tomllib.loads((FINETUNE_INSTRUMENT_DIR / "finetune.caliper.toml").read_text(encoding="utf-8"))
    assert manifest["instrument"]["kind"] == "blueprint"
    assert manifest["instrument"]["blueprint"] == "finetune.blueprint.toml"

    bp_text = FINETUNE_BLUEPRINT_PATH.read_text(encoding="utf-8")
    bp = tomllib.loads(bp_text)
    assert bp["caliper_blueprint"] == 4
    assert len(bp["panel"]) == 1
    assert bp["panel"][0]["id"] == "finetune"
    assert bp["panel"][0]["primitive"] == "ui"
    assert bp["panel"][0]["title"] == "Fine-Tune"
    assert [prog["id"] for prog in bp["program"]] == ["finetune_stage"]
    assert {st["id"] for st in bp["state"]} == {
        "selected_step",
        "parent_sample_idx",
        "fork_sample_idx",
        "fork_loss_start",
    }

    custom = render_finetune_blueprint(bp_text, parent_id="run-a", fork_id="run-b")
    assert "run:run-a/sample_128/history" in custom
    assert "run:run-b/sample_128/history" in custom
    assert "run:finetune-1/" not in custom
    assert "run:finetune-2/" not in custom

    # Simultaneous replacement: swapping parent_id and fork_id must not collide.
    swapped = tomllib.loads(render_finetune_blueprint(bp_text, parent_id="finetune-2", fork_id="finetune-1"))
    sources_by_id = {src["id"]: src.get("catalog") for src in swapped["source"]}
    assert sources_by_id["parent_sample_hist"] == "run:finetune-2/sample_128/history"
    assert sources_by_id["parent_loss"] == "run:finetune-2/loss"
    assert sources_by_id["fork_sample_hist"] == "run:finetune-1/sample_128/history"
    assert sources_by_id["fork_loss_raw"] == "run:finetune-1/loss"


def test_wait_for_ui_frames_polls_program_status_ui_telemetry() -> None:
    class _FakeClient:
        def __init__(self, responses):
            self._responses = list(responses)
            self._idx = 0

        def call(self, name: str, /, **kwargs):
            if name == "program.status":
                resp = self._responses[min(self._idx, len(self._responses) - 1)]
                self._idx += 1
                return resp
            return {}

    ok_client = _FakeClient(
        [
            {"programs": [{"id": "finetune_stage", "ui": {"frames": 0, "error": None}}]},
            {"programs": [{"id": "finetune_stage", "ui": {"frames": 2, "error": None}}]},
            {"programs": [{"id": "finetune_stage", "ui": {"frames": 3, "error": None}}]},
        ]
    )
    entry = wait_for_ui_frames(ok_client, program_id="finetune_stage", min_frames=3, timeout=5.0)
    assert entry["ui"]["frames"] == 3

    err_client = _FakeClient(
        [{"programs": [{"id": "finetune_stage", "ui": {"frames": 1, "error": "boom"}}]}]
    )
    with pytest.raises(UnetAppError, match="boom"):
        wait_for_ui_frames(err_client, program_id="finetune_stage", min_frames=3, timeout=5.0)


def test_replay_helpers_synthetic_and_recorded_loader(tmp_path: Path) -> None:
    parent = build_synthetic_run(is_fork=False, start_step=1, end_step=200, sample_every=50, lr=1e-4)
    fork = build_synthetic_run(is_fork=True, start_step=101, end_step=200, sample_every=50, lr=1e-3)
    assert parent["synthetic_sample_steps"] == [0, 50, 100, 150, 200]
    assert fork["synthetic_sample_steps"] == [100, 150, 200]
    assert len(parent["norms"][200]) == 32
    assert np.linalg.norm(fork["norms"][200]) > np.linalg.norm(parent["norms"][200])

    img_p = make_synthetic_sample(1000, is_fork=False, size=128)
    img_f = make_synthetic_sample(1000, is_fork=True, size=128)
    assert img_p.size == (128, 128) and img_f.size == (128, 128)
    assert not np.array_equal(np.asarray(img_p), np.asarray(img_f))

    # Write a minimal recorded run folder and verify load_recorded_run parses it cleanly.
    rec_dir = tmp_path / "rec"
    (rec_dir / "samples").mkdir(parents=True)
    img_p.save(rec_dir / "samples" / "step-0000.jpg")
    img_p.save(rec_dir / "samples" / "step-0050.jpg")
    events = [
        {"event": "start", "run": "finetune-1", "start": 1, "steps": 50, "lr": 1e-4, "groups": [f"g{i}" for i in range(4)]},
        {"event": "sample", "step": 0},
        {"event": "norms", "step": 0, "norms": [0.0, 0.0, 0.0, 0.0]},
        {"event": "step", "step": 1, "loss": 0.25, "lr": 1e-4, "grad_norm": 0.04},
        {"event": "step", "step": 50, "loss": 0.19, "lr": 1e-4, "grad_norm": 0.03},
        {"event": "norms", "step": 50, "norms": [1.0, 1.0, 1.0, 1.0]},
        {"event": "sample", "step": 50},
        {"event": "end", "step": 50},
    ]
    (rec_dir / "telemetry.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    loaded = load_recorded_run(rec_dir)
    assert loaded["first_step"] == 1
    assert loaded["last_step"] == 50
    assert loaded["num_groups"] == 4
    assert sorted(loaded["sample_files"]) == [0, 50]
    assert loaded["norms"][50] == [1.0, 1.0, 1.0, 1.0]

    # Missing lr in both start and step events must fall back to LEARNING_RATE cleanly.
    no_lr_dir = tmp_path / "rec_no_lr"
    no_lr_dir.mkdir(parents=True)
    no_lr_events = [
        {"event": "start", "run": "finetune-1", "start": 1, "steps": 2},
        {"event": "step", "step": 1, "loss": 0.25},
        {"event": "step", "step": 2, "loss": 0.21},
    ]
    (no_lr_dir / "telemetry.jsonl").write_text("\n".join(json.dumps(e) for e in no_lr_events) + "\n", encoding="utf-8")
    loaded_no_lr = load_recorded_run(no_lr_dir)
    assert loaded_no_lr["lr"] == pytest.approx(LEARNING_RATE)


def _is_nonfinite_sample_value(value) -> bool:
    if value is None or isinstance(value, str):
        return True
    if isinstance(value, (int, float)):
        return not math.isfinite(float(value))
    return False


def _state_map(client) -> dict[str, object]:
    return {
        str(item["id"]): item.get("value")
        for item in (client.call("state.get").get("states") or [])
        if isinstance(item, dict) and "id" in item
    }


def test_finetune_view_offline_synthetic_hidden_caliper(tmp_path: Path) -> None:
    caliper_bin = _find_caliper_bin()
    if caliper_bin is None:
        pytest.skip("Caliper binary not available in PATH or CALIPER_BIN")

    workspace = tmp_path / "workspace"
    data_dir = tmp_path / "data"
    env = {
        "CALIPER_RUN_PYTHON": sys.executable,
        "PYTHONPATH": str(PIECES_DIR.parent / "src"),
    }

    with CaliperAppSession(
        caliper_bin,
        workspace_dir=workspace,
        data_dir=data_dir,
        instruments_dirs=(INSTRUMENTS_DIR,),
        window_size="1440x900",
        env=env,
    ) as session:
        assert session.client is not None
        hashes = register_workspace_pieces(session.client, workspace, PIECES_DIR)
        assert "finetune_stage" in hashes

        # 1. Start parent only first with a kept checkpoint at step 5 (< 10) and keep it alive
        #    briefly so we can verify pre-fork "Waiting for fork" and then fork via run.fork.
        ctl = HostedFinetuneController(session.client)
        start_finetune_replay_runs(
            session.client,
            workspace,
            synthetic=True,
            fork_id=None,
            steps=100,
            sample_every=25,
            sample_delay=0.035,
            checkpoint_at=(5, 50),
            hold_after=30.0,
            wait=False,
            timeout=60.0,
        )
        ctl.wait_for_step("finetune-1", 100, timeout=60.0, poll_s=0.1)
        deadline = time.monotonic() + 15.0
        p_steps_live: list[int] = []
        while time.monotonic() < deadline:
            vals = ctl.catalog_sample("run:finetune-1/sample_128/steps").get("slice", {}).get("values") or []
            p_steps_live = [int(round(float(v))) for v in vals]
            if p_steps_live and p_steps_live[-1] == 100:
                break
            time.sleep(0.05)
        assert p_steps_live[0] == 0 and p_steps_live[-1] == 100

        load_instrument(session.client, view="finetune", piece_hashes=hashes)
        wait_for_ui_frames(session.client, program_id="finetune_stage", min_frames=3)
        rep_waiting = check_blueprint(session.client, width=1440, height=900, reveal=True)
        assert_clean_blueprint_check(rep_waiting, max_frame_ms=16.0, allow_missing_sources=True)

        # 2. Fork finetune-2 from finetune-1 at small step 5 (< 10) via real HostedFinetuneController.fork_finetune
        #    so run:finetune-2/loss genuinely carries 5 leading NaNs from RunConnection.
        ctl.fork_finetune("finetune-1", fork_id="finetune-2", step=5, params={"lr": 1e-3})
        ctl.wait_for_completion(["finetune-2"], timeout=60.0, poll_s=0.2)
        ctl.stop_run("finetune-1")
        ctl.wait_for_completion(["finetune-1"], timeout=15.0, poll_s=0.1)

        raw_loss_vals = ctl.catalog_sample("run:finetune-2/loss", start=[0], count=[10]).get("slice", {}).get("values") or []
        assert len(raw_loss_vals) >= 10
        assert all(_is_nonfinite_sample_value(v) for v in raw_loss_vals[:5]), f"Expected 5 leading NaNs, got {raw_loss_vals[:6]!r}"
        assert not _is_nonfinite_sample_value(raw_loss_vals[5]), f"Expected finite loss at index 5, got {raw_loss_vals[5]!r}"

        # Wait for UI frames to advance fork_loss_start past the 5 leading NaNs and verify zero nan_values.
        wait_for_ui_frames(session.client, program_id="finetune_stage", min_frames=3)
        assert _state_map(session.client).get("fork_loss_start") == 5
        rep_forked = check_blueprint(session.client, width=1440, height=900, reveal=True)
        assert_clean_blueprint_check(rep_forked, max_frame_ms=16.0)

        # Verify short-slice automatic recovery when fork_loss_start exceeds fork_loss_raw length.
        session.client.call("state.set", id="fork_loss_start", value=9999)
        wait_for_ui_frames(session.client, program_id="finetune_stage", min_frames=3)
        assert _state_map(session.client).get("fork_loss_start") == 5
        rep_recovered = check_blueprint(session.client, width=1440, height=900, reveal=True)
        assert_clean_blueprint_check(rep_recovered, max_frame_ms=16.0)

    ws2 = tmp_path / "workspace_pair"
    data2 = tmp_path / "data_pair"
    with CaliperAppSession(
        caliper_bin,
        workspace_dir=ws2,
        data_dir=data2,
        instruments_dirs=(INSTRUMENTS_DIR,),
        window_size="1440x900",
        env=env,
    ) as session:
        assert session.client is not None
        hashes = register_workspace_pieces(session.client, ws2, PIECES_DIR)
        replay = start_finetune_replay_runs(
            session.client,
            ws2,
            synthetic=True,
            fork_step=800,
            steps=1000,
            sample_every=100,
            sample_delay=0.035,
            wait=True,
            timeout=60.0,
        )
        p_steps = replay["parent_sample_steps"]
        f_steps = replay["fork_sample_steps"]
        assert p_steps[0] == 0 and p_steps[-1] == 1000
        assert f_steps[0] == 800 and f_steps[-1] == 1000

        load_instrument(session.client, view="finetune", piece_hashes=hashes)
        wait_for_ui_frames(session.client, program_id="finetune_stage", min_frames=3)

        # Each retained sample remains available after both runs finish.
        for sample_step in sorted(set(p_steps + f_steps)):
            set_finetune_step(session.client, sample_step)
            state = _state_map(session.client)
            parent_index = min(range(len(p_steps)), key=lambda i: abs(p_steps[i] - sample_step))
            fork_index = min(range(len(f_steps)), key=lambda i: abs(f_steps[i] - sample_step))
            assert state["parent_sample_idx"] == parent_index
            assert state["fork_sample_idx"] == fork_index
            report_sample = check_blueprint(session.client, width=1440, height=900, reveal=True)
            assert_clean_blueprint_check(report_sample, max_frame_ms=16.0)

        # Pre-fork step 400 (standard and narrow viewports to verify clipped pre-fork pill text)
        set_finetune_step(session.client, 400, parent_steps=p_steps, fork_steps=f_steps)
        rep_400 = check_blueprint(session.client, width=1440, height=900, reveal=True)
        assert_clean_blueprint_check(rep_400, max_frame_ms=16.0)
        rep_400_narrow = check_blueprint(session.client, width=640, height=480, reveal=True)
        assert_clean_blueprint_check(rep_400_narrow, max_frame_ms=16.0)

        # Fork boundary step 800
        set_finetune_step(session.client, 800, parent_steps=p_steps, fork_steps=f_steps)
        rep_800 = check_blueprint(session.client, width=1440, height=900, reveal=True)
        assert_clean_blueprint_check(rep_800, max_frame_ms=16.0)

        # Post-fork diverged step 1000 (both 1440x900 and 2560x1440)
        set_finetune_step(session.client, 1000, parent_steps=p_steps, fork_steps=f_steps)
        rep_1000 = check_blueprint(session.client, width=1440, height=900, reveal=True)
        assert_clean_blueprint_check(rep_1000, max_frame_ms=16.0)

        rep_2560 = check_blueprint(session.client, width=2560, height=1440, reveal=True)
        assert_clean_blueprint_check(rep_2560, max_frame_ms=16.0)

        # Return to Follow Latest and capture a real frame
        set_finetune_step(session.client, None)
        shot = session.capture(tmp_path / "finetune-synthetic.png")
        assert shot.is_file()
        with Image.open(shot) as im:
            assert im.size[0] >= 1440 and im.size[1] >= 900
            assert np.asarray(im).std() > 10.0
