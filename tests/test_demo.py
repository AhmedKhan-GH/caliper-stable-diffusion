"""Unit and end-to-end hidden-Caliper tests for the unattended Stable Diffusion demo."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tomllib

import numpy as np
from PIL import Image
import pytest

from caliper_diffusion import demo
from caliper_diffusion.app import PACKAGE_ROOT
from caliper_diffusion.demo import (
    DEFAULT_FORK_ID,
    DEFAULT_PARENT_ID,
    DEMO_SCREENSHOTS,
    CommandError,
    DemoError,
    HostedFinetuneError,
    RealSpeedRecorder,
    _run_hosted_finetune_while_recording,
    _select_prefork_step,
    _wait_for_runs_while_recording,
    parse_window_size,
    resolve_caliper_bin,
    run_demo,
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


def test_pyproject_declares_demo_console_script() -> None:
    pyproject = tomllib.loads((PACKAGE_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = pyproject["project"]["scripts"]
    assert scripts["caliper-diffusion"] == "caliper_diffusion.capture:main"
    assert scripts["caliper-diffusion-demo"] == "caliper_diffusion.demo:main"


def test_parse_window_size_and_prefork_selection() -> None:
    assert parse_window_size("1440x900") == (1440, 900)
    assert parse_window_size("1920X1080") == (1920, 1080)
    with pytest.raises(DemoError):
        parse_window_size("1440")
    with pytest.raises(DemoError):
        parse_window_size("100x100")

    replay_parent = list(range(0, 1001, 50))
    assert _select_prefork_step(replay_parent, 755) == 400
    short_parent = [0, 50, 100, 150, 200]
    assert _select_prefork_step(short_parent, 100) == 50
    assert _select_prefork_step([0, 25, 50], 25) == 0


def test_resolve_caliper_bin_prefers_explicit_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bin = tmp_path / "caliper"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    assert resolve_caliper_bin(fake_bin) == fake_bin.resolve()

    monkeypatch.setenv("CALIPER_BIN", str(fake_bin))
    assert resolve_caliper_bin(None) == fake_bin.resolve()


def test_real_speed_recorder_durations_and_cleanup(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    rec = RealSpeedRecorder(frames_dir, fps=30, default_tail_seconds=0.75)
    rec.frames = [
        {"path": frames_dir / "frame-000001.png", "t": 10.00, "phase": "live", "max_gap": None},
        {"path": frames_dir / "frame-000002.png", "t": 10.22, "phase": "live", "max_gap": None},
        {"path": frames_dir / "frame-000003.png", "t": 15.22, "phase": "gap", "max_gap": 1.5},
        {"path": frames_dir / "frame-000004.png", "t": 19.22, "phase": "end", "max_gap": None},
    ]
    durations = rec.compute_durations()
    assert len(durations) == 4
    assert durations[0] == pytest.approx(0.22, abs=1e-6)
    assert durations[1] == pytest.approx(5.00, abs=1e-6)
    assert durations[2] == pytest.approx(1.50, abs=1e-6)
    assert durations[3] == pytest.approx(0.75, abs=1e-6)

    rec.cleanup()
    assert not frames_dir.exists()


def test_demo_main_rejects_missing_noaa_or_replay_before_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bin = tmp_path / "caliper"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    monkeypatch.delenv("CALIPER_SD_NOAA_DIR", raising=False)

    empty_noaa = tmp_path / "empty-noaa"
    empty_noaa.mkdir()
    rc = demo.main(
        [
            "--caliper-bin",
            str(fake_bin),
            "--noaa-dir",
            str(empty_noaa),
            "--output-dir",
            str(tmp_path / "out1"),
            "--no-video",
        ]
    )
    assert rc == 1

    missing_replay = tmp_path / "missing-replay"
    rc2 = demo.main(
        [
            "--caliper-bin",
            str(fake_bin),
            "--finetune-replay-dir",
            str(missing_replay),
            "--output-dir",
            str(tmp_path / "out2"),
            "--no-video",
        ]
    )
    assert rc2 == 1


@pytest.mark.parametrize(
    ("synthetic", "fork_step", "finetune_steps"),
    [
        (True, 0, 200),
        (True, -5, 200),
        (True, 200, 200),
        (True, 250, 200),
        (False, 0, 200),
        (False, 200, 200),
        (False, 250, 200),
    ],
)
def test_run_demo_rejects_invalid_fork_step_bounds(
    tmp_path: Path,
    synthetic: bool,
    fork_step: int,
    finetune_steps: int,
) -> None:
    fake_bin = tmp_path / "caliper"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    with pytest.raises(DemoError, match="fork_step"):
        run_demo(
            output_dir=tmp_path / "out",
            caliper_bin=fake_bin,
            synthetic=synthetic,
            finetune_steps=finetune_steps,
            fork_step=fork_step,
            no_video=True,
        )


class _StubRecorder:
    def __init__(self) -> None:
        self.phases: list[str] = []

    def capture(self, _session: object, *, phase: str) -> None:
        self.phases.append(phase)


class _StubHostedController:
    def __init__(
        self,
        polls: list[dict[str, dict[str, object]]],
        *,
        fork_error: Exception | None = None,
        stop_error_on: set[str] | None = None,
    ) -> None:
        self._polls = list(polls)
        self._fork_error = fork_error
        self._stop_error_on = set(stop_error_on or ())
        self.started: list[dict[str, object]] = []
        self.fork_calls: list[dict[str, object]] = []
        self.stop_calls: list[tuple[str, float]] = []

    def start_finetune(self, **kwargs: object) -> dict[str, object]:
        self.started.append(kwargs)
        return {"run_id": kwargs.get("run_id")}

    def list_runs(self) -> dict[str, dict[str, object]]:
        if len(self._polls) > 1:
            return self._polls.pop(0)
        return self._polls[0]

    def run_state(self, run_id: str) -> dict[str, object]:
        return {"run_id": run_id}

    def run_logs(self, run_id: str, *, lines: int = 25) -> list[str]:
        return [f"{run_id}: log line"]

    def fork_finetune(
        self,
        parent_id: str,
        *,
        fork_id: str,
        step: int | None,
        params: dict[str, object],
    ) -> dict[str, object]:
        self.fork_calls.append(
            {
                "parent_id": parent_id,
                "fork_id": fork_id,
                "step": step,
                "params": params,
            }
        )
        if self._fork_error is not None:
            raise self._fork_error
        return {"run_id": fork_id}

    def stop_run(self, run_id: str, *, kill_after_s: float = 10.0) -> dict[str, object]:
        self.stop_calls.append((run_id, kill_after_s))
        if run_id in self._stop_error_on:
            raise HostedFinetuneError(f"stop failed for {run_id}")
        return {"run_id": run_id, "stopped": True}


def test_hosted_finetune_forks_from_kept_checkpoint_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "workspace"
    noaa = tmp_path / "noaa"
    noaa.mkdir()
    monkeypatch.setattr(
        demo,
        "inspect_run_checkpoints",
        lambda _runs_dir, run_ids: {rid: {"count": 1} for rid in run_ids},
    )

    ctl = _StubHostedController(
        polls=[
            {DEFAULT_PARENT_ID: {"state": "running", "step": 50}},
            {DEFAULT_PARENT_ID: {"state": "running", "step": 105}},
            {
                DEFAULT_PARENT_ID: {"state": "completed", "step": 200, "exit_code": 0},
                DEFAULT_FORK_ID: {"state": "completed", "step": 200, "exit_code": 0},
            },
        ]
    )
    recorder = _StubRecorder()

    result = _run_hosted_finetune_while_recording(
        ctl,  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
        recorder,  # type: ignore[arg-type]
        workspace_dir=ws,
        noaa_dir=noaa,
        steps=200,
        fork_step=100,
        fork_lr=1e-3,
        sample_every=50,
        accept_license=True,
        poll_interval=0.005,
        timeout=5.0,
    )

    assert ctl.fork_calls == [
        {
            "parent_id": DEFAULT_PARENT_ID,
            "fork_id": DEFAULT_FORK_ID,
            "step": 100,
            "params": {"lr": 1e-3},
        }
    ]
    assert result["fork_trigger_step"] == 105
    assert ctl.stop_calls == []


def test_hosted_finetune_stops_runs_on_fork_error_and_early_exit(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    noaa = tmp_path / "noaa"
    noaa.mkdir()

    ctl_fork_err = _StubHostedController(
        polls=[{DEFAULT_PARENT_ID: {"state": "running", "step": 100}}],
        fork_error=CommandError("run.fork", "run.not_ready", "not ready"),
        stop_error_on={DEFAULT_PARENT_ID},
    )
    with pytest.raises(DemoError, match="Failed to fork hosted run"):
        _run_hosted_finetune_while_recording(
            ctl_fork_err,  # type: ignore[arg-type]
            object(),  # type: ignore[arg-type]
            _StubRecorder(),  # type: ignore[arg-type]
            workspace_dir=ws,
            noaa_dir=noaa,
            steps=200,
            fork_step=100,
            fork_lr=1e-3,
            sample_every=50,
            accept_license=True,
            poll_interval=0.005,
            timeout=5.0,
        )
    assert ctl_fork_err.fork_calls[0]["step"] == 100
    assert ctl_fork_err.stop_calls == [(DEFAULT_PARENT_ID, 5.0), (DEFAULT_FORK_ID, 5.0)]

    ctl_nonzero = _StubHostedController(
        polls=[{DEFAULT_PARENT_ID: {"state": "exited", "step": 120, "exit_code": 2}}],
    )
    with pytest.raises(DemoError, match="exited with code 2"):
        _run_hosted_finetune_while_recording(
            ctl_nonzero,  # type: ignore[arg-type]
            object(),  # type: ignore[arg-type]
            _StubRecorder(),  # type: ignore[arg-type]
            workspace_dir=ws,
            noaa_dir=noaa,
            steps=200,
            fork_step=100,
            fork_lr=1e-3,
            sample_every=50,
            accept_license=True,
            poll_interval=0.005,
            timeout=5.0,
        )
    assert ctl_nonzero.fork_calls == []
    assert ctl_nonzero.stop_calls == [(DEFAULT_PARENT_ID, 5.0), (DEFAULT_FORK_ID, 5.0)]

    ctl_early = _StubHostedController(
        polls=[{DEFAULT_PARENT_ID: {"state": "completed", "step": 50, "exit_code": 0}}],
    )
    with pytest.raises(DemoError, match="before reaching fork step 100"):
        _run_hosted_finetune_while_recording(
            ctl_early,  # type: ignore[arg-type]
            object(),  # type: ignore[arg-type]
            _StubRecorder(),  # type: ignore[arg-type]
            workspace_dir=ws,
            noaa_dir=noaa,
            steps=200,
            fork_step=100,
            fork_lr=1e-3,
            sample_every=50,
            accept_license=True,
            poll_interval=0.005,
            timeout=5.0,
        )
    assert ctl_early.fork_calls == []
    assert ctl_early.stop_calls == [(DEFAULT_PARENT_ID, 5.0), (DEFAULT_FORK_ID, 5.0)]


def test_hosted_finetune_and_wait_stop_runs_on_timeout(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    noaa = tmp_path / "noaa"
    noaa.mkdir()

    ctl_timeout = _StubHostedController(
        polls=[{DEFAULT_PARENT_ID: {"state": "running", "step": 10}}],
    )
    with pytest.raises(DemoError, match="Timed out waiting for hosted fine-tune"):
        _run_hosted_finetune_while_recording(
            ctl_timeout,  # type: ignore[arg-type]
            object(),  # type: ignore[arg-type]
            _StubRecorder(),  # type: ignore[arg-type]
            workspace_dir=ws,
            noaa_dir=noaa,
            steps=200,
            fork_step=100,
            fork_lr=1e-3,
            sample_every=50,
            accept_license=True,
            poll_interval=0.005,
            timeout=0.02,
        )
    assert ctl_timeout.stop_calls == [(DEFAULT_PARENT_ID, 5.0), (DEFAULT_FORK_ID, 5.0)]

    ctl_wait_timeout = _StubHostedController(
        polls=[{DEFAULT_PARENT_ID: {"state": "running"}}],
    )
    with pytest.raises(DemoError, match="Timed out waiting for fine-tune runs"):
        _wait_for_runs_while_recording(
            ctl_wait_timeout,  # type: ignore[arg-type]
            object(),  # type: ignore[arg-type]
            _StubRecorder(),  # type: ignore[arg-type]
            (DEFAULT_PARENT_ID, DEFAULT_FORK_ID),
            phase="finetune_live",
            poll_interval=0.005,
            timeout=0.02,
        )
    assert ctl_wait_timeout.stop_calls == [(DEFAULT_PARENT_ID, 5.0), (DEFAULT_FORK_ID, 5.0)]


def test_demo_main_synthetic_end_to_end_hidden_caliper(tmp_path: Path) -> None:
    caliper_bin = _find_caliper_bin()
    if caliper_bin is None:
        pytest.skip("Caliper binary not available in PATH or CALIPER_BIN")

    out_dir = tmp_path / "demo-out"
    has_ffmpeg = shutil.which("ffmpeg") is not None
    argv = [
        "--synthetic",
        "--caliper-bin",
        str(caliper_bin),
        "--output-dir",
        str(out_dir),
        "--size",
        "1440x900",
    ]
    if not has_ffmpeg:
        argv.append("--no-video")

    rc = demo.main(argv)
    assert rc == 0

    summary_path = out_dir / "demo-summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["mode"] == "synthetic"
    assert summary["finetune_mode"] == "synthetic"
    assert summary["size"] == {"width": 1440, "height": 900}

    expected_view_keys = (
        "unet",
        "unet_pinned",
        "word_attribution",
        "finetune_prefork",
        "finetune_fork",
        "finetune_diverged",
    )
    for key in expected_view_keys:
        view_check = summary["views"][key]
        assert view_check["ok"] is True, f"View {key} failed check: {view_check!r}"
        assert view_check["runtime_errors"] == []
        assert view_check["lint"] == []
        assert view_check["nan_values"] == []
        assert view_check["clipped_text"] == []
        assert view_check["overlapping_text"] == []
        assert view_check["total_frame_ms"] <= 16.0

    arrays: dict[str, np.ndarray] = {}
    for filename in DEMO_SCREENSHOTS:
        path = out_dir / filename
        assert path.is_file(), f"Missing screenshot: {filename}"
        with Image.open(path) as im:
            assert im.size[0] >= 1440 and im.size[1] >= 900
            arr = np.asarray(im)
            assert float(arr.std()) > 10.0, f"Screenshot appears blank: {filename}"
            arrays[filename] = arr

    # Key interactive transitions must produce distinct rendered frames.
    assert not np.array_equal(arrays["demo-attribution-coral.png"], arrays["demo-attribution-light.png"])
    assert not np.array_equal(arrays["demo-unet-eval51.png"], arrays["demo-unet-pinned-down1.png"])
    assert not np.array_equal(arrays["demo-finetune-prefork.png"], arrays["demo-finetune-diverged.png"])

    if has_ffmpeg:
        mp4 = out_dir / "demo-live.mp4"
        assert mp4.is_file()
        raw_head = mp4.read_bytes()[:32]
        assert b"ftyp" in raw_head
        assert mp4.stat().st_size > 10_000
        assert summary["video"]["frames"] >= 15
        assert summary["video"]["duration_seconds"] > 1.0

    # Temporary recorded frame PNGs must be cleaned up on exit.
    assert not (out_dir / ".demo-work" / "frames").exists()
