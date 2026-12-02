"""Unattended end-to-end Stable Diffusion demo for Caliper App.

Runs one hidden Caliper App session that streams all 51 U-Net evaluations live across the
Model 3D (U-Net) and Word Attribution views, then runs or replays a forked LoRA fine-tune
in the Fine-Tune view while recording PNG screenshots, a real-speed MP4 video, and a JSON
verification summary.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from .app import (
    INSTRUMENTS_DIR,
    PACKAGE_ROOT,
    PIECES_DIR,
    CaliperAppSession,
    UnetAppError,
    assert_clean_blueprint_check,
    check_blueprint,
    load_instrument,
    register_workspace_pieces,
    set_finetune_step,
    start_finetune_replay_runs,
    wait_for_draw_running,
    wait_for_ui_frames,
)
from .architecture import SLABS
from .hosted_finetune import (
    CommandError,
    DEFAULT_FORK_ID,
    DEFAULT_PARENT_ID,
    HostedFinetuneController,
    HostedFinetuneError,
    inspect_run_checkpoints,
    stop_process,
)
from .live_stream import LiveDiffusionStream
from .replay_finetune import load_recorded_run

FINETUNE_SCRIPT_PATH = Path(__file__).resolve().parent / "finetune.py"

DEMO_SCREENSHOTS: tuple[str, ...] = (
    "demo-unet-live.png",
    "demo-attribution-stack.png",
    "demo-attribution-coral.png",
    "demo-attribution-light.png",
    "demo-unet-eval51.png",
    "demo-unet-pinned-down1.png",
    "demo-finetune-prefork.png",
    "demo-finetune-fork.png",
    "demo-finetune-diverged.png",
)

_DEFAULT_WORDS: tuple[dict[str, Any], ...] = (
    {"index": 1, "text": "a"},
    {"index": 2, "text": "coral"},
    {"index": 3, "text": "reef"},
    {"index": 5, "text": "underwater"},
    {"index": 6, "text": "photograph"},
    {"index": 8, "text": "soft"},
    {"index": 9, "text": "light"},
)
_DEFAULT_WORD_INDICES: tuple[int, ...] = tuple(int(w["index"]) for w in _DEFAULT_WORDS)
_SYNTHETIC_WORD_CENTERS: tuple[tuple[float, float], ...] = (
    (0.50, 0.50),  # a
    (0.72, 0.34),  # coral
    (0.65, 0.60),  # reef
    (0.38, 0.28),  # underwater
    (0.52, 0.52),  # photograph
    (0.24, 0.66),  # soft
    (0.18, 0.50),  # light
)
_FOCUS_SCRUB_STOPS: tuple[float, ...] = (0.0, 1.0, 2.0, 4.0, 6.0, -1.0)
_FINISHED_RUN_STATES: frozenset[str] = frozenset({"exited", "completed", "stopped"})


class DemoError(RuntimeError):
    """Raised when any step of the unattended Stable Diffusion demo fails."""


def resolve_caliper_bin(explicit: str | Path | None = None) -> Path:
    """Locate the Caliper App executable from CLI flag, environment, PATH, or app bundle."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_bin = (os.environ.get("CALIPER_BIN") or "").strip()
    if env_bin:
        candidates.append(Path(env_bin))
    which_bin = shutil.which("caliper")
    if which_bin:
        candidates.append(Path(which_bin))
    candidates.extend(
        (
            Path("/Applications/Caliper.app/Contents/MacOS/caliper"),
            Path.home() / "Applications" / "Caliper.app" / "Contents" / "MacOS" / "caliper",
        )
    )
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()
    searched = ", ".join(str(c) for c in candidates)
    raise DemoError(f"Caliper executable not found (pass --caliper-bin or set CALIPER_BIN). Checked: {searched}")


def parse_window_size(size: str) -> tuple[int, int]:
    """Parse a ``WxH`` window geometry string into positive ``(width, height)`` integers."""
    width_s, sep, height_s = str(size).strip().lower().partition("x")
    if not sep:
        raise DemoError(f"Invalid --size value {size!r}; expected WxH such as 1440x900.")
    try:
        width = int(width_s)
        height = int(height_s)
    except ValueError as exc:
        raise DemoError(f"Invalid --size value {size!r}; expected WxH integers.") from exc
    if width < 320 or height < 240:
        raise DemoError(f"Window size {width}x{height} is too small; expected at least 320x240.")
    return width, height


def _detect_demo_hf_home() -> Path | None:
    """Detect the Demo Manager ``models/hf`` cache from environment, package layout, or venv layout."""
    env_hf = (os.environ.get("HF_HOME") or "").strip()
    if env_hf:
        return Path(env_hf)
    for root in (PACKAGE_ROOT.resolve().parent, Path(sys.prefix).resolve().parent):
        if (root / "demo.json").is_file():
            return root / "models" / "hf"
    return None


def _build_child_env(work_dir: Path, *, for_live_producer: bool = False) -> dict[str, str]:
    """Build subprocess environment with demo venv Python, PYTHONPATH, and HuggingFace cache."""
    env = os.environ.copy()
    env.pop("CALIPER_NETIO", None)
    env.pop("CALIPER_TEST_NO_WINDOW", None)
    src_dir = str((PACKAGE_ROOT / "src").resolve())
    existing_pp = env.get("PYTHONPATH", "")
    parts = [p for p in existing_pp.split(os.pathsep) if p]
    if src_dir not in parts:
        parts.insert(0, src_dir)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["CALIPER_RUN_PYTHON"] = sys.executable

    hf_home = _detect_demo_hf_home()
    if hf_home is not None:
        env.setdefault("HF_HOME", str(hf_home))
        env.setdefault("HF_HUB_CACHE", str(hf_home / "hub"))
        env.setdefault("HF_XET_CACHE", str(hf_home / "xet"))

    if for_live_producer:
        env["CALIPER_SESSION"] = "0"
        env["CALIPER_DATA_DIR"] = str((work_dir / "producer-caliper-data").resolve())
        env["TMPDIR"] = str((work_dir / "tmp").resolve())
        env["MPLCONFIGDIR"] = str((work_dir / "matplotlib").resolve())
    return env


def _resolve_noaa_dir(explicit: Path | None) -> Path | None:
    """Resolve a populated NOAA JPEG folder from CLI flag, CALIPER_SD_NOAA_DIR, or repo default."""
    if explicit is not None:
        folder = Path(explicit).resolve()
        if not folder.is_dir() or not any(folder.glob("*.jpg")):
            raise DemoError(f"--noaa-dir does not contain any .jpg training photos: {folder}")
        return folder
    env_dir = (os.environ.get("CALIPER_SD_NOAA_DIR") or "").strip()
    if env_dir:
        cand = Path(env_dir).resolve()
        if cand.is_dir() and any(cand.glob("*.jpg")):
            return cand
    repo_default = (PACKAGE_ROOT / "finetune" / "data" / "noaa").resolve()
    if repo_default.is_dir() and any(repo_default.glob("*.jpg")):
        return repo_default
    return None


def _read_log_tail(log_path: Path, lines: int = 30) -> str:
    if not log_path.is_file():
        return ""
    try:
        raw = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(raw[-lines:])


def _wait_for_link_file(
    link_file: Path,
    *,
    process: subprocess.Popen,
    log_path: Path,
    timeout: float = 180.0,
) -> str:
    """Wait until the live producer writes its HTTP stream URL into ``link_file``."""
    deadline = time.monotonic() + float(timeout)
    while True:
        if link_file.is_file():
            try:
                text = link_file.read_text(encoding="utf-8").strip()
            except OSError:
                text = ""
            if text.startswith("http://") or text.startswith("https://"):
                return text
        if process.poll() is not None:
            tail = _read_log_tail(log_path)
            raise DemoError(
                f"Live producer exited with code {process.returncode} before publishing stream URL.\n{tail}"
            )
        if time.monotonic() >= deadline:
            tail = _read_log_tail(log_path)
            raise DemoError(f"Timed out waiting for live producer URL in {link_file} after {timeout:.1f}s.\n{tail}")
        time.sleep(0.05)


def _program_entry(client: Any, program_id: str) -> dict[str, Any] | None:
    status = client.call("program.status")
    for entry in status.get("programs", []):
        if isinstance(entry, dict) and entry.get("id") == program_id:
            return entry
    return None


def _draw_step(entry: Mapping[str, Any] | None) -> tuple[str, int]:
    if not isinstance(entry, Mapping):
        return "", 0
    if entry.get("error"):
        raise DemoError(f"Program {entry.get('id')!r} derive error: {entry['error']!r}")
    draw = entry.get("draw")
    if not isinstance(draw, Mapping):
        return "", 0
    if draw.get("error"):
        raise DemoError(f"Program {entry.get('id')!r} draw error: {draw['error']!r}")
    return str(draw.get("state") or ""), int(draw.get("resource_step") or 0)


def _blueprint_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "ok": bool(report.get("ok")),
        "total_frame_ms": round(float(report.get("total_frame_ms") or 0.0), 3),
        "runtime_errors": list(report.get("runtime_errors") or ()),
        "lint": list(report.get("lint") or ()),
        "nan_values": list(report.get("nan_values") or ()),
        "clipped_text": list(report.get("clipped_text") or ()),
        "overlapping_text": list(report.get("overlapping_text") or ()),
    }


def _screenshot_metadata(path: Path) -> dict[str, Any]:
    with Image.open(path) as im:
        width, height = im.size
    return {
        "path": str(path),
        "width": int(width),
        "height": int(height),
        "bytes": int(path.stat().st_size),
    }


def _select_prefork_step(parent_steps: Sequence[int], fork_boundary: int) -> int:
    """Pick the parent sample step before ``fork_boundary`` closest to ``fork_boundary // 2``."""
    prior = [int(s) for s in parent_steps if int(s) < int(fork_boundary)]
    if not prior:
        return int(parent_steps[0])
    nonzero = [s for s in prior if s > 0]
    pool = nonzero if nonzero else prior
    target = int(fork_boundary) // 2
    return min(pool, key=lambda s: (abs(s - target), s))


def _query_sample_steps(
    ctl: HostedFinetuneController,
    run_id: str,
    *,
    timeout: float = 15.0,
) -> list[int]:
    """Read ``run:<run_id>/sample_128/steps`` from Caliper App catalog once available."""
    source_id = f"run:{run_id}/sample_128/steps"
    deadline = time.monotonic() + float(timeout)
    while True:
        try:
            vals = ctl.catalog_sample(source_id).get("slice", {}).get("values") or []
            steps = [int(round(float(v))) for v in vals]
            if steps:
                return steps
        except (CommandError, HostedFinetuneError, ValueError, TypeError):
            pass
        if time.monotonic() >= deadline:
            raise DemoError(f"Timed out waiting for catalog sample steps from {source_id}")
        time.sleep(0.1)


class RealSpeedRecorder:
    """Capture timestamped PNG frames from Caliper App and mux a 1.0x real-speed MP4 via ffmpeg."""

    def __init__(
        self,
        frames_dir: str | Path,
        *,
        fps: int = 30,
        default_tail_seconds: float = 0.8,
    ) -> None:
        self.frames_dir = Path(frames_dir)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.fps = max(1, int(fps))
        self.min_frame_s = 1.0 / float(self.fps)
        self.default_tail_seconds = max(self.min_frame_s, float(default_tail_seconds))
        self.frames: list[dict[str, Any]] = []

    def capture(
        self,
        session: CaliperAppSession,
        *,
        phase: str,
        max_gap: float | None = None,
        copy_to: str | Path | None = None,
    ) -> Path:
        """Capture one PNG frame alongside ``time.monotonic()`` and optionally save a screenshot copy."""
        idx = len(self.frames) + 1
        frame_path = self.frames_dir / f"frame-{idx:06d}.png"
        session.capture(frame_path)
        ts = time.monotonic()
        self.frames.append(
            {
                "path": frame_path,
                "t": ts,
                "phase": str(phase),
                "max_gap": None if max_gap is None else float(max_gap),
            }
        )
        if copy_to is not None:
            dest = Path(copy_to)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            shutil.copyfile(frame_path, tmp)
            os.replace(tmp, dest)
            return dest
        return frame_path

    def compute_durations(self) -> list[float]:
        """Compute per-frame durations from wall-clock monotonic deltas."""
        count = len(self.frames)
        if count == 0:
            return []
        durations: list[float] = []
        for idx in range(count - 1):
            raw_dt = float(self.frames[idx + 1]["t"]) - float(self.frames[idx]["t"])
            dt = max(self.min_frame_s, raw_dt)
            cap = self.frames[idx]["max_gap"]
            if cap is not None:
                dt = min(dt, max(self.min_frame_s, float(cap)))
            durations.append(dt)
        durations.append(self.default_tail_seconds)
        return durations

    def encode_mp4(self, out_mp4: str | Path) -> dict[str, Any]:
        """Mux recorded PNG frames into a real-speed H.264 MP4 using ``ffmpeg -f concat``."""
        if not self.frames:
            raise DemoError("Cannot encode demo video: zero frames were recorded.")
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise DemoError("ffmpeg not found in PATH; install ffmpeg or pass --no-video.")

        durations = self.compute_durations()
        concat_path = self.frames_dir / "frames.concat.txt"
        lines: list[str] = []
        for entry, dur in zip(self.frames, durations):
            escaped = str(Path(entry["path"]).resolve()).replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
            lines.append(f"duration {dur:.6f}")
        last_escaped = str(Path(self.frames[-1]["path"]).resolve()).replace("'", "'\\''")
        lines.append(f"file '{last_escaped}'")
        concat_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        target = Path(out_mp4).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_mp4 = target.with_name(f".{target.stem}.{os.getpid()}.tmp.mp4")
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_path),
            "-vf",
            f"fps={self.fps},scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp_mp4),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise DemoError(f"ffmpeg failed (exit {proc.returncode}): {proc.stderr.strip()}")
            os.replace(tmp_mp4, target)
        finally:
            if tmp_mp4.exists():
                try:
                    tmp_mp4.unlink()
                except OSError:
                    pass

        return {
            "path": str(target),
            "frames": len(self.frames),
            "duration_seconds": round(sum(durations), 3),
            "bytes": int(target.stat().st_size),
            "fps": self.fps,
        }

    def cleanup(self) -> None:
        """Delete temporary recorded frame PNGs and concat metadata."""
        shutil.rmtree(self.frames_dir, ignore_errors=True)


def _synthetic_eval_payload(
    rng: np.random.Generator,
    evaluation: int,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Build one synthetic U-Net + DAAM + x0 evaluation frame for offline demo tests."""
    progress = float(evaluation) / 51.0
    noise_scale = max(0.05, 0.8 * (1.0 - progress))
    slab_maps: dict[str, np.ndarray] = {}
    for idx, spec in enumerate(SLABS):
        res = int(spec["res"])
        yy, xx = np.mgrid[0:res, 0:res].astype(np.float32) / max(res - 1, 1)
        cx = 0.5 + 0.20 * np.sin(evaluation * 0.14 + idx * 0.35)
        cy = 0.5 + 0.20 * np.cos(evaluation * 0.11 + idx * 0.42)
        scale = 1.0 if int(spec["ch"]) == 4 else (4.0 + 2.8 * idx)
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) * (6.0 + 0.25 * idx)) * scale
        slab_maps[spec["name"]] = np.maximum(
            0.05,
            blob + 0.3 * scale + rng.normal(0.0, noise_scale, size=(res, res)),
        ).astype(np.float32)

    dy, dx = np.mgrid[0:64, 0:64].astype(np.float32) / 63.0
    daam_words = np.zeros((len(_SYNTHETIC_WORD_CENTERS), 64, 64), dtype=np.float32)
    for w, (cy, cx) in enumerate(_SYNTHETIC_WORD_CENTERS):
        drift_x = cx + 0.05 * np.sin(evaluation * 0.12 + w * 0.7)
        drift_y = cy + 0.04 * np.cos(evaluation * 0.09 + w * 0.5)
        sigma = 0.025 + 0.008 * (w % 3)
        blob = np.exp(-((dx - drift_x) ** 2 + (dy - drift_y) ** 2) / (2.0 * sigma))
        amp = (0.6 + 0.25 * w) * (0.4 + 1.8 * progress)
        noise = rng.uniform(0.0, 0.08 * amp, size=(64, 64)).astype(np.float32)
        daam_words[w] = np.maximum(0.01, blob * amp + noise).astype(np.float32)

    gy, gx = np.mgrid[0:128, 0:128].astype(np.float32) / 127.0
    coral_mask = np.exp(-((gx - 0.35) ** 2 + (gy - 0.72) ** 2) / 0.06)
    sun_mask = np.exp(-((gx - 0.50) ** 2 + (gy - 0.16) ** 2) / 0.07)
    r = 18.0 + 215.0 * coral_mask * progress + 120.0 * sun_mask
    g = 75.0 + 115.0 * (1.0 - gy) + 95.0 * sun_mask + 45.0 * coral_mask
    b = 110.0 + 125.0 * (1.0 - gy * 0.7) + 40.0 * sun_mask
    x0_128 = np.stack(
        (
            np.clip(r, 0.0, 255.0).astype(np.uint8),
            np.clip(g, 0.0, 255.0).astype(np.uint8),
            np.clip(b, 0.0, 255.0).astype(np.uint8),
        ),
        axis=-1,
    )
    x0_512 = np.repeat(np.repeat(x0_128, 4, axis=0), 4, axis=1)
    return slab_maps, daam_words, x0_128, x0_512


def _run_synthetic_stream_producer(
    *,
    link_file: Path,
    step_delay: float = 0.045,
    wait_viewer: float = 30.0,
    hold_seconds: float = 120.0,
) -> int:
    """Publish 51 synthetic U-Net + DAAM evaluations over LiveDiffusionStream and hold until stopped."""
    rng = np.random.default_rng(42)
    with LiveDiffusionStream(
        valid_tokens=11,
        words=_DEFAULT_WORDS,
        include_slabs=True,
        include_attention=False,
        include_daam=True,
        wait_viewer=float(wait_viewer),
        hold_seconds=float(hold_seconds),
        link_file=link_file,
    ) as stream:
        for eval_idx in range(1, 52):
            slab_maps, daam_words, x0_128, x0_512 = _synthetic_eval_payload(rng, eval_idx)
            stream.publish_evaluation(
                eval_idx,
                inference_step=1 if eval_idx <= 2 else eval_idx - 1,
                timestep=max(1, 981 - (eval_idx - 1) * 20),
                startup_correction=(eval_idx == 2),
                x0_128=x0_128,
                x0_512=x0_512,
                slab_maps=slab_maps,
                daam_words_3d=daam_words,
                daam_word_indices=_DEFAULT_WORD_INDICES,
            )
            if step_delay > 0.0 and eval_idx < 51:
                time.sleep(step_delay)
    return 0


def _start_live_producer(
    *,
    work_dir: Path,
    link_file: Path,
    log_path: Path,
    synthetic: bool,
    accept_license: bool,
) -> tuple[subprocess.Popen, Any]:
    """Launch either the real MPS capture producer or the offline synthetic stream producer."""
    if link_file.exists():
        link_file.unlink()
    env = _build_child_env(work_dir, for_live_producer=True)
    env["CALIPER_RUN_LINK_FILE"] = str(link_file.resolve())
    for key in ("CALIPER_DATA_DIR", "TMPDIR", "MPLCONFIGDIR"):
        Path(env[key]).mkdir(parents=True, exist_ok=True)

    if synthetic:
        cmd = [
            sys.executable,
            "-m",
            "caliper_diffusion.demo",
            "--_synthetic-producer",
            "--_link-file",
            str(link_file.resolve()),
        ]
    else:
        live_capture_dir = work_dir / "live-capture"
        live_capture_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "caliper_diffusion.capture",
            "--output",
            str(live_capture_dir.resolve()),
            "--live",
            "--with-daam",
            "--wait-viewer",
            "45",
            "--hold-seconds",
            "180",
            "--no-export",
        ]
        if accept_license:
            cmd.append("--accept-license")

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = log_path.open("wb")
    try:
        proc = subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT, env=env)
    except BaseException:
        log_handle.close()
        raise
    return proc, log_handle


def _finish_live_producer(
    client: Any,
    process: subprocess.Popen,
    log_path: Path,
    *,
    timeout: float = 30.0,
) -> None:
    """Ask the holding live producer to stop via ``caliper.stop`` and wait for exit code 0."""
    if process.poll() is None:
        try:
            client.call("run.action", name="caliper.stop")
        except (CommandError, HostedFinetuneError):
            pass
    try:
        rc = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        stop_process(process, timeout=10.0)
        tail = _read_log_tail(log_path)
        raise DemoError(f"Live producer did not exit cleanly within {timeout:.1f}s.\n{tail}") from exc
    if rc != 0:
        tail = _read_log_tail(log_path)
        raise DemoError(f"Live producer exited with non-zero code {rc}.\n{tail}")


def _tail_run_logs(ctl: HostedFinetuneController, run_id: str, *, lines: int = 25) -> str:
    """Fetch recent logs for a managed run without masking an active failure."""
    try:
        return "\n".join(ctl.run_logs(run_id, lines=lines))
    except Exception:
        return ""


def _stop_runs_best_effort(
    ctl: HostedFinetuneController,
    run_ids: Sequence[str] = (DEFAULT_PARENT_ID, DEFAULT_FORK_ID),
) -> None:
    """Best-effort stop of managed fine-tune runs on failure, timeout, or cancellation."""
    for rid in dict.fromkeys(str(r) for r in run_ids):
        try:
            ctl.stop_run(rid, kill_after_s=5.0)
        except Exception:
            pass


def _wait_for_runs_while_recording(
    ctl: HostedFinetuneController,
    session: CaliperAppSession,
    recorder: RealSpeedRecorder,
    run_ids: Sequence[str],
    *,
    phase: str,
    poll_interval: float = 0.14,
    timeout: float = 300.0,
) -> dict[str, dict[str, Any]]:
    """Poll managed fine-tune runs until completion while recording live frames."""
    targets = [str(rid) for rid in run_ids]
    deadline = time.monotonic() + float(timeout)
    last_capture = 0.0
    try:
        while True:
            runs = ctl.list_runs()
            pending: list[str] = []
            for rid in targets:
                entry = runs.get(rid)
                if entry is None:
                    pending.append(rid)
                    continue
                state = str(entry.get("state") or "")
                if state == "failed":
                    tail = _tail_run_logs(ctl, rid)
                    raise DemoError(f"Fine-tune run {rid} failed: {entry.get('error')}\n{tail}")
                if state in _FINISHED_RUN_STATES:
                    exit_code = entry.get("exit_code")
                    if exit_code not in (0, None):
                        tail = _tail_run_logs(ctl, rid)
                        raise DemoError(f"Fine-tune run {rid} exited with code {exit_code}.\n{tail}")
                    continue
                pending.append(rid)

            now = time.monotonic()
            if now - last_capture >= poll_interval:
                recorder.capture(session, phase=phase)
                last_capture = time.monotonic()

            if not pending:
                return {rid: runs[rid] for rid in targets}
            if time.monotonic() >= deadline:
                states = {rid: (runs.get(rid) or {}).get("state") for rid in pending}
                raise DemoError(f"Timed out waiting for fine-tune runs to complete: {states}")
            time.sleep(min(0.05, poll_interval))
    except BaseException:
        _stop_runs_best_effort(ctl, (*targets, DEFAULT_PARENT_ID, DEFAULT_FORK_ID))
        raise


def _run_hosted_finetune_while_recording(
    ctl: HostedFinetuneController,
    session: CaliperAppSession,
    recorder: RealSpeedRecorder,
    *,
    workspace_dir: Path,
    noaa_dir: Path,
    steps: int,
    fork_step: int,
    fork_lr: float,
    sample_every: int,
    accept_license: bool,
    poll_interval: float = 0.25,
    timeout: float = 3600.0,
) -> dict[str, Any]:
    """Start hosted MPS LoRA fine-tune, fork at ``fork_step``, and record until completion."""
    ws = workspace_dir.resolve()
    try:
        rel_script = FINETUNE_SCRIPT_PATH.resolve().relative_to(ws).as_posix()
    except ValueError:
        dst = ws / "scripts" / "finetune.py"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(FINETUNE_SCRIPT_PATH, dst)
        rel_script = "scripts/finetune.py"

    try:
        ctl.start_finetune(
            script=rel_script,
            run_id=DEFAULT_PARENT_ID,
            data_dir=noaa_dir.resolve(),
            steps=int(steps),
            sample_every=int(sample_every),
            accept_license=bool(accept_license),
        )

        deadline = time.monotonic() + float(timeout)
        forked = False
        fork_trigger_step: int | None = None
        last_capture = 0.0

        while True:
            runs = ctl.list_runs()
            parent = runs.get(DEFAULT_PARENT_ID)
            fork = runs.get(DEFAULT_FORK_ID)

            if parent is not None:
                p_state = str(parent.get("state") or "")
                if p_state == "failed":
                    tail = _tail_run_logs(ctl, DEFAULT_PARENT_ID)
                    raise DemoError(f"Hosted run {DEFAULT_PARENT_ID} failed: {parent.get('error')}\n{tail}")
                if p_state in _FINISHED_RUN_STATES:
                    exit_code = parent.get("exit_code")
                    if exit_code not in (0, None):
                        tail = _tail_run_logs(ctl, DEFAULT_PARENT_ID)
                        raise DemoError(f"Hosted run {DEFAULT_PARENT_ID} exited with code {exit_code}.\n{tail}")
                if not forked:
                    step_val = parent.get("step")
                    if step_val is None and p_state in ("running", "paused"):
                        try:
                            step_val = ctl.run_state(DEFAULT_PARENT_ID).get("step")
                        except CommandError:
                            step_val = None
                    step_reached = (
                        isinstance(step_val, int)
                        and not isinstance(step_val, bool)
                        and step_val >= int(fork_step)
                    )
                    if p_state in _FINISHED_RUN_STATES and not step_reached:
                        tail = _tail_run_logs(ctl, DEFAULT_PARENT_ID)
                        raise DemoError(
                            f"Hosted run {DEFAULT_PARENT_ID} finished at step {step_val} before reaching fork step {fork_step}.\n{tail}"
                        )
                    if step_reached:
                        try:
                            ctl.fork_finetune(
                                DEFAULT_PARENT_ID,
                                fork_id=DEFAULT_FORK_ID,
                                step=int(fork_step),
                                params={"lr": float(fork_lr)},
                            )
                        except (CommandError, HostedFinetuneError) as exc:
                            tail = _tail_run_logs(ctl, DEFAULT_PARENT_ID)
                            raise DemoError(
                                f"Failed to fork hosted run {DEFAULT_PARENT_ID} at step {fork_step}: {exc}\n{tail}"
                            ) from exc
                        forked = True
                        fork_trigger_step = step_val

            if fork is not None:
                f_state = str(fork.get("state") or "")
                if f_state == "failed":
                    tail = _tail_run_logs(ctl, DEFAULT_FORK_ID)
                    raise DemoError(f"Hosted run {DEFAULT_FORK_ID} failed: {fork.get('error')}\n{tail}")
                if f_state in _FINISHED_RUN_STATES:
                    f_exit_code = fork.get("exit_code")
                    if f_exit_code not in (0, None):
                        tail = _tail_run_logs(ctl, DEFAULT_FORK_ID)
                        raise DemoError(f"Hosted run {DEFAULT_FORK_ID} exited with code {f_exit_code}.\n{tail}")

            now = time.monotonic()
            if now - last_capture >= poll_interval:
                recorder.capture(session, phase="finetune_live")
                last_capture = time.monotonic()

            if forked and parent is not None and fork is not None:
                p_done = str(parent.get("state") or "") in _FINISHED_RUN_STATES
                f_done = str(fork.get("state") or "") in _FINISHED_RUN_STATES
                if p_done and f_done:
                    for rid, entry in ((DEFAULT_PARENT_ID, parent), (DEFAULT_FORK_ID, fork)):
                        exit_code = entry.get("exit_code")
                        if exit_code not in (0, None):
                            tail = _tail_run_logs(ctl, rid)
                            raise DemoError(f"Hosted run {rid} exited with code {exit_code}.\n{tail}")
                    return {
                        "fork_trigger_step": fork_trigger_step,
                        "runs": {DEFAULT_PARENT_ID: parent, DEFAULT_FORK_ID: fork},
                        "checkpoints": inspect_run_checkpoints(ws / "runs", (DEFAULT_PARENT_ID, DEFAULT_FORK_ID)),
                    }

            if time.monotonic() >= deadline:
                raise DemoError(
                    f"Timed out waiting for hosted fine-tune and fork runs (forked={forked})."
                )
            time.sleep(min(0.1, poll_interval))
    except BaseException:
        _stop_runs_best_effort(ctl, (DEFAULT_PARENT_ID, DEFAULT_FORK_ID))
        raise


def run_demo(
    *,
    output_dir: str | Path,
    work_dir: str | Path | None = None,
    caliper_bin: str | Path | None = None,
    mcp_bin: str | Path | None = None,
    size: str = "1440x900",
    accept_license: bool = False,
    noaa_dir: str | Path | None = None,
    finetune_replay_dir: str | Path | None = None,
    finetune_steps: int = 200,
    fork_step: int = 100,
    fork_lr: float = 1e-3,
    sample_every: int = 50,
    synthetic: bool = False,
    no_video: bool = False,
) -> dict[str, Any]:
    """Run the full unattended 3-view Stable Diffusion demo inside one hidden Caliper App session."""
    started = time.monotonic()
    width, height = parse_window_size(size)
    resolved_caliper = resolve_caliper_bin(caliper_bin)
    resolved_mcp = Path(mcp_bin).resolve() if mcp_bin is not None else None
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch = Path(work_dir).resolve() if work_dir is not None else (out_dir / ".demo-work")
    scratch.mkdir(parents=True, exist_ok=True)

    # Validate fine-tune source mode up front before spending GPU time on Part 1 & Part 2.
    replay_parent_dir: Path | None = None
    replay_fork_dir: Path | None = None
    replay_steps = int(finetune_steps)
    resolved_noaa: Path | None = None
    if synthetic:
        finetune_mode = "synthetic"
    elif finetune_replay_dir is not None:
        finetune_mode = "replay"
    else:
        finetune_mode = "hosted"

    if finetune_mode in ("hosted", "synthetic") and not (0 < int(fork_step) < int(finetune_steps)):
        raise DemoError(
            f"Invalid fine-tune step bounds: expected 0 < fork_step < finetune_steps "
            f"(got fork_step={fork_step}, finetune_steps={finetune_steps})."
        )

    if finetune_mode == "replay":
        replay_root = Path(finetune_replay_dir).resolve()
        replay_parent_dir = replay_root / DEFAULT_PARENT_ID
        replay_fork_dir = replay_root / DEFAULT_FORK_ID
        parent_meta = load_recorded_run(replay_parent_dir)
        fork_meta = load_recorded_run(replay_fork_dir)
        replay_steps = max(int(parent_meta["last_step"]), int(fork_meta["last_step"]))
    elif finetune_mode == "hosted":
        resolved_noaa = _resolve_noaa_dir(Path(noaa_dir) if noaa_dir is not None else None)
        if resolved_noaa is None:
            raise DemoError(
                "No NOAA training photos found for hosted fine-tuning. Pass --noaa-dir <dir> "
                "(24 photos from finetune/noaa-photos.json), --finetune-replay-dir <dir>, or --synthetic."
            )

    if not no_video and not shutil.which("ffmpeg"):
        raise DemoError("ffmpeg not found in PATH; install ffmpeg or pass --no-video.")

    workspace_dir = scratch / "workspace"
    data_dir = scratch / "data"
    frames_dir = scratch / "frames"
    link_file = scratch / "live-stream.link"
    producer_log = scratch / "live-producer.log"
    app_log = scratch / "caliper-app.log"

    recorder = RealSpeedRecorder(frames_dir)
    producer: subprocess.Popen | None = None
    producer_log_handle = None
    screenshots: dict[str, dict[str, Any]] = {}
    views_report: dict[str, dict[str, Any]] = {}
    finetune_summary: dict[str, Any] = {"mode": finetune_mode}

    try:
        producer, producer_log_handle = _start_live_producer(
            work_dir=scratch,
            link_file=link_file,
            log_path=producer_log,
            synthetic=synthetic,
            accept_license=accept_license,
        )
        live_url = _wait_for_link_file(
            link_file,
            process=producer,
            log_path=producer_log,
            timeout=60.0 if synthetic else 300.0,
        )

        app_env = _build_child_env(scratch, for_live_producer=False)
        with CaliperAppSession(
            resolved_caliper,
            workspace_dir=workspace_dir,
            data_dir=data_dir,
            live_url=live_url,
            instruments_dirs=(INSTRUMENTS_DIR,),
            window_size=f"{width}x{height}",
            mcp_bin=resolved_mcp,
            env=app_env,
            log_path=app_log,
        ) as session:
            assert session.client is not None
            hashes = register_workspace_pieces(session.client, workspace_dir, PIECES_DIR)

            # ---- Part 1: Live U-Net (evaluations 1..26) ----
            load_instrument(session.client, view="unet", piece_hashes=hashes)
            live_deadline = time.monotonic() + (90.0 if synthetic else 600.0)
            unet_live_saved = False
            last_capture = 0.0
            while True:
                if producer.poll() is not None and producer.returncode != 0:
                    tail = _read_log_tail(producer_log)
                    raise DemoError(f"Live producer exited unexpectedly with code {producer.returncode}.\n{tail}")
                entry = _program_entry(session.client, "unet_slabs")
                draw_state, res_step = _draw_step(entry)
                now = time.monotonic()
                if draw_state == "running" and res_step >= 1:
                    if not unet_live_saved and res_step >= 18:
                        shot = recorder.capture(
                            session,
                            phase="unet_live",
                            copy_to=out_dir / "demo-unet-live.png",
                        )
                        screenshots["demo-unet-live.png"] = _screenshot_metadata(shot)
                        unet_live_saved = True
                        last_capture = time.monotonic()
                    elif now - last_capture >= 0.14:
                        recorder.capture(session, phase="unet_live")
                        last_capture = time.monotonic()
                    if res_step >= 26:
                        if not unet_live_saved:
                            shot = recorder.capture(
                                session,
                                phase="unet_live",
                                copy_to=out_dir / "demo-unet-live.png",
                            )
                            screenshots["demo-unet-live.png"] = _screenshot_metadata(shot)
                            unet_live_saved = True
                        break
                if time.monotonic() >= live_deadline:
                    raise DemoError(
                        f"Timed out waiting for live U-Net stream to reach evaluation 26 (state={draw_state!r}, step={res_step})."
                    )
                time.sleep(0.03)

            # ---- Part 2: Live Word Attribution (evaluations 27..51) ----
            load_instrument(session.client, view="word_attribution", piece_hashes=hashes)
            last_capture = 0.0
            while True:
                if producer.poll() is not None and producer.returncode != 0:
                    tail = _read_log_tail(producer_log)
                    raise DemoError(f"Live producer exited unexpectedly with code {producer.returncode}.\n{tail}")
                entry = _program_entry(session.client, "word_attribution_layers")
                draw_state, res_step = _draw_step(entry)
                now = time.monotonic()
                if draw_state == "running" and res_step >= 1 and now - last_capture >= 0.14:
                    recorder.capture(session, phase="word_attribution_live")
                    last_capture = time.monotonic()
                if draw_state == "running" and res_step >= 51:
                    break
                if time.monotonic() >= live_deadline:
                    raise DemoError(
                        f"Timed out waiting for Word Attribution to reach evaluation 51 (state={draw_state!r}, step={res_step})."
                    )
                time.sleep(0.03)

            # Evaluation 51: Word Attribution full stack + focus_word scrub.
            session.client.call("state.set", id="focus_word", value=-1.0)
            wait_for_ui_frames(session.client, program_id="word_attribution_stage", min_frames=3)
            rep_attr = check_blueprint(session.client, width=width, height=height, reveal=True)
            assert_clean_blueprint_check(rep_attr)
            views_report["word_attribution"] = _blueprint_summary(rep_attr)
            shot = recorder.capture(
                session,
                phase="word_attribution_eval51",
                max_gap=1.5,
                copy_to=out_dir / "demo-attribution-stack.png",
            )
            screenshots["demo-attribution-stack.png"] = _screenshot_metadata(shot)

            focus_copies = {
                1.0: out_dir / "demo-attribution-coral.png",
                6.0: out_dir / "demo-attribution-light.png",
            }
            for focus_val in _FOCUS_SCRUB_STOPS:
                session.client.call("state.set", id="focus_word", value=float(focus_val))
                wait_for_ui_frames(session.client, program_id="word_attribution_stage", min_frames=3)
                copy_dest = focus_copies.get(focus_val)
                shot = recorder.capture(
                    session,
                    phase="word_attribution_scrub",
                    max_gap=0.55,
                    copy_to=copy_dest,
                )
                if copy_dest is not None:
                    screenshots[copy_dest.name] = _screenshot_metadata(shot)

            # Switch back to U-Net at evaluation 51 and pin slab 4 (down1).
            load_instrument(session.client, view="unet", piece_hashes=hashes)
            wait_for_draw_running(session.client, "unet_slabs", min_resource_step=51, timeout=30.0)
            session.client.call("state.set", id="selected_slab", value=-1)
            wait_for_ui_frames(session.client, program_id="unet_stage", min_frames=3)
            rep_unet = check_blueprint(session.client, width=width, height=height, reveal=True)
            assert_clean_blueprint_check(rep_unet)
            views_report["unet"] = _blueprint_summary(rep_unet)
            shot = recorder.capture(
                session,
                phase="unet_eval51",
                max_gap=1.5,
                copy_to=out_dir / "demo-unet-eval51.png",
            )
            screenshots["demo-unet-eval51.png"] = _screenshot_metadata(shot)

            session.client.call("state.set", id="selected_slab", value=4)
            wait_for_ui_frames(session.client, program_id="unet_stage", min_frames=3)
            rep_unet_pinned = check_blueprint(session.client, width=width, height=height, reveal=True)
            assert_clean_blueprint_check(rep_unet_pinned)
            views_report["unet_pinned"] = _blueprint_summary(rep_unet_pinned)
            shot = recorder.capture(
                session,
                phase="unet_pinned",
                max_gap=0.9,
                copy_to=out_dir / "demo-unet-pinned-down1.png",
            )
            screenshots["demo-unet-pinned-down1.png"] = _screenshot_metadata(shot)

            # Stop the live producer cleanly before starting Part 3.
            _finish_live_producer(session.client, producer, producer_log, timeout=30.0)
            producer = None

            # ---- Part 3: Fine-Tune and Fork ----
            ctl = HostedFinetuneController(session.client)
            load_instrument(session.client, view="finetune", piece_hashes=hashes)
            recorder.capture(session, phase="finetune_init", max_gap=1.5)

            if finetune_mode == "synthetic":
                start_finetune_replay_runs(
                    session.client,
                    workspace_dir,
                    synthetic=True,
                    fork_step=int(fork_step),
                    steps=int(finetune_steps),
                    sample_every=int(sample_every),
                    step_delay=0.004,
                    sample_delay=0.04,
                    wait=False,
                    timeout=120.0,
                )
                _wait_for_runs_while_recording(
                    ctl,
                    session,
                    recorder,
                    (DEFAULT_PARENT_ID, DEFAULT_FORK_ID),
                    phase="finetune_live",
                    poll_interval=0.14,
                    timeout=180.0,
                )
            elif finetune_mode == "replay":
                assert replay_parent_dir is not None and replay_fork_dir is not None
                start_finetune_replay_runs(
                    session.client,
                    workspace_dir,
                    parent_source=replay_parent_dir,
                    fork_source=replay_fork_dir,
                    steps=replay_steps,
                    step_delay=0.004,
                    sample_delay=0.04,
                    wait=False,
                    timeout=240.0,
                )
                _wait_for_runs_while_recording(
                    ctl,
                    session,
                    recorder,
                    (DEFAULT_PARENT_ID, DEFAULT_FORK_ID),
                    phase="finetune_live",
                    poll_interval=0.14,
                    timeout=240.0,
                )
            else:
                assert resolved_noaa is not None
                hosted_info = _run_hosted_finetune_while_recording(
                    ctl,
                    session,
                    recorder,
                    workspace_dir=workspace_dir,
                    noaa_dir=resolved_noaa,
                    steps=int(finetune_steps),
                    fork_step=int(fork_step),
                    fork_lr=float(fork_lr),
                    sample_every=int(sample_every),
                    accept_license=bool(accept_license),
                    poll_interval=0.25,
                    timeout=3600.0,
                )
                finetune_summary["fork_trigger_step"] = hosted_info["fork_trigger_step"]
                finetune_summary["checkpoints"] = hosted_info["checkpoints"]

            parent_sample_steps = _query_sample_steps(ctl, DEFAULT_PARENT_ID)
            fork_sample_steps = _query_sample_steps(ctl, DEFAULT_FORK_ID)
            fork_boundary = int(fork_sample_steps[0])
            prefork_step = _select_prefork_step(parent_sample_steps, fork_boundary)
            final_step = int(parent_sample_steps[-1])

            finetune_summary.update(
                {
                    "parent_sample_steps": parent_sample_steps,
                    "fork_sample_steps": fork_sample_steps,
                    "prefork_step": prefork_step,
                    "fork_step": fork_boundary,
                    "final_step": final_step,
                }
            )

            wait_for_ui_frames(session.client, program_id="finetune_stage", min_frames=3)
            scrub_stops = (
                ("finetune_prefork", prefork_step, "demo-finetune-prefork.png"),
                ("finetune_fork", fork_boundary, "demo-finetune-fork.png"),
                ("finetune_diverged", final_step, "demo-finetune-diverged.png"),
            )
            for view_key, step_val, filename in scrub_stops:
                set_finetune_step(
                    session.client,
                    step_val,
                    parent_steps=parent_sample_steps,
                    fork_steps=fork_sample_steps,
                    wait_frames=3,
                )
                rep_ft = check_blueprint(session.client, width=width, height=height, reveal=True)
                assert_clean_blueprint_check(rep_ft)
                views_report[view_key] = _blueprint_summary(rep_ft)
                shot = recorder.capture(
                    session,
                    phase="finetune_scrub",
                    max_gap=0.9,
                    copy_to=out_dir / filename,
                )
                screenshots[filename] = _screenshot_metadata(shot)

        video_info: dict[str, Any] | None = None
        if not no_video:
            video_info = recorder.encode_mp4(out_dir / "demo-live.mp4")

        summary = {
            "mode": "synthetic" if synthetic else "real",
            "finetune_mode": finetune_mode,
            "size": {"width": width, "height": height},
            "views": views_report,
            "screenshots": screenshots,
            "video": video_info,
            "finetune": finetune_summary,
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
        summary_path = out_dir / "demo-summary.json"
        tmp_summary = summary_path.with_suffix(".json.tmp")
        tmp_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_summary, summary_path)
        return summary
    finally:
        if producer is not None:
            stop_process(producer, timeout=15.0)
        if producer_log_handle is not None:
            try:
                producer_log_handle.close()
            except Exception:
                pass
        recorder.cleanup()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output folder for PNG screenshots, demo-live.mp4, and demo-summary.json",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Scratch folder for workspace, data, and live capture (defaults to <output-dir>/.demo-work)",
    )
    parser.add_argument("--caliper-bin", type=Path, default=None, help="Path to the Caliper App executable")
    parser.add_argument("--mcp-bin", type=Path, default=None, help="Optional path to caliper-mcp binary")
    parser.add_argument("--size", type=str, default="1440x900", help="Hidden window size WxH (default: 1440x900)")
    parser.add_argument(
        "--accept-license",
        action="store_true",
        help="Forward CreativeML OpenRAIL-M license acceptance to capture.py and finetune.py",
    )
    parser.add_argument(
        "--noaa-dir",
        type=Path,
        default=None,
        help="Directory with the 24 NOAA JPEGs (defaults to finetune/data/noaa when populated)",
    )
    parser.add_argument(
        "--finetune-replay-dir",
        type=Path,
        default=None,
        help="Replay recorded finetune-1/ and finetune-2/ runs instead of running a new GPU fine-tune",
    )
    parser.add_argument("--finetune-steps", type=int, default=200, help="Fine-tune total steps (default: 200)")
    parser.add_argument("--fork-step", type=int, default=100, help="Step at which to fork finetune-2 (default: 100)")
    parser.add_argument("--fork-lr", type=float, default=1e-3, help="Learning rate for finetune-2 fork (default: 1e-3)")
    parser.add_argument("--sample-every", type=int, default=50, help="Sample image interval (default: 50)")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run offline with a synthetic 51-step live stream and synthetic fine-tune runs (no weights or MPS)",
    )
    parser.add_argument("--no-video", action="store_true", help="Skip encoding demo-live.mp4")
    # Internal helper flags used by --synthetic to isolate the live stream in a child process.
    parser.add_argument("--_synthetic-producer", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_link-file", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args._synthetic_producer:
        if args._link_file is None:
            raise SystemExit("--_link-file is required with --_synthetic-producer")
        return _run_synthetic_stream_producer(link_file=args._link_file)

    if args.output_dir is None:
        parser.error("--output-dir is required")

    try:
        summary = run_demo(
            output_dir=args.output_dir,
            work_dir=args.work_dir,
            caliper_bin=args.caliper_bin,
            mcp_bin=args.mcp_bin,
            size=args.size,
            accept_license=args.accept_license,
            noaa_dir=args.noaa_dir,
            finetune_replay_dir=args.finetune_replay_dir,
            finetune_steps=args.finetune_steps,
            fork_step=args.fork_step,
            fork_lr=args.fork_lr,
            sample_every=args.sample_every,
            synthetic=args.synthetic,
            no_video=args.no_video,
        )
    except (DemoError, UnetAppError, HostedFinetuneError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 1

    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
