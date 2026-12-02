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
    DEMO_SCREENSHOTS,
    DemoError,
    RealSpeedRecorder,
    _select_prefork_step,
    parse_window_size,
    resolve_caliper_bin,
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
