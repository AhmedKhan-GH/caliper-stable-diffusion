"""Lightweight managed-run replay of recorded or synthetic SD 1.5 LoRA fine-tune runs.

Streams the exact Caliper run views published by ``finetune.py`` (``loss``, ``lr``,
``lr_used``, ``grad_norm``, ``sample``, ``sample_128``, ``photo``, ``lora_norms``,
``lora_norm_steps``) from recorded ``telemetry.jsonl`` and ``samples/step-*.jpg``
artifacts (or synthetic data for offline tests) without executing a new GPU training run.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

if __package__ in (None, ""):
    _SRC_DIR = str(Path(__file__).resolve().parents[1])
    if _SRC_DIR not in sys.path:
        sys.path.insert(0, _SRC_DIR)
    from caliper_diffusion.finetune import (
        LEARNING_RATE,
        PHOTO_LIVE_SIZE,
        SAMPLE_COMPACT_SIZE,
        SAMPLE_LIVE_SIZE,
        _current_server,
        _immediate_publish,
        _prepare_live_views,
        format_lora_norms,
        resize_rgb_uint8,
    )
else:
    from .finetune import (
        LEARNING_RATE,
        PHOTO_LIVE_SIZE,
        SAMPLE_COMPACT_SIZE,
        SAMPLE_LIVE_SIZE,
        _current_server,
        _immediate_publish,
        _prepare_live_views,
        format_lora_norms,
        resize_rgb_uint8,
    )


def load_recorded_run(run_dir: str | Path) -> dict[str, Any]:
    """Load ``telemetry.jsonl`` and sample paths from a verified fine-tune run folder."""
    folder = Path(run_dir)
    telemetry_path = folder / "telemetry.jsonl"
    if not telemetry_path.is_file():
        raise FileNotFoundError(f"Telemetry log not found: {telemetry_path}")

    start_ev: dict[str, Any] | None = None
    steps: dict[int, dict[str, Any]] = {}
    norms: dict[int, list[float]] = {}
    sample_steps: list[int] = []
    for raw in telemetry_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        ev = json.loads(raw)
        kind = ev.get("event")
        if kind == "start":
            start_ev = ev
        elif kind == "step":
            steps[int(ev["step"])] = ev
        elif kind == "norms":
            norms[int(ev["step"])] = [float(v) for v in ev["norms"]]
        elif kind == "sample":
            sample_steps.append(int(ev["step"]))

    if not steps:
        raise ValueError(f"No step events found in {telemetry_path}")

    ordered_steps = sorted(steps)
    first_step = int(start_ev["start"]) if start_ev and "start" in start_ev else ordered_steps[0]
    last_step = ordered_steps[-1]
    groups = list(start_ev["groups"]) if start_ev and start_ev.get("groups") else []
    num_groups = len(groups) or (len(next(iter(norms.values()))) if norms else 32)
    raw_lr = steps[ordered_steps[0]].get("lr")
    if raw_lr is None and start_ev is not None:
        raw_lr = start_ev.get("lr")
    first_lr = float(LEARNING_RATE if raw_lr is None else raw_lr)

    samples_dir = folder / "samples"
    sample_files: dict[int, Path] = {}
    for st in sorted(set(sample_steps)):
        cand = samples_dir / f"step-{st:04d}.jpg"
        if cand.is_file():
            sample_files[st] = cand

    return {
        "dir": folder,
        "first_step": first_step,
        "last_step": last_step,
        "lr": first_lr,
        "num_groups": num_groups,
        "steps": steps,
        "norms": norms,
        "sample_files": sample_files,
    }


def make_synthetic_sample(step: int, *, is_fork: bool, size: int = SAMPLE_LIVE_SIZE) -> Image.Image:
    """Create a deterministic coral-like RGB image that diverges visibly after a fork."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(max(1, size - 1))
    progress = min(1.0, max(0.0, step / 1000.0))
    # Shared reef scene baseline
    reef = np.exp(-((xx - 0.48) ** 2 + (yy - 0.72) ** 2) / 0.09)
    plate = np.exp(-((xx - 0.68) ** 2 + (yy - 0.48) ** 2) / 0.05)
    glow = np.exp(-((xx - 0.35) ** 2 + (yy - 0.16) ** 2) / 0.08)

    r = 24.0 + (170.0 + 35.0 * progress) * reef + 115.0 * plate + 70.0 * glow
    g = 86.0 + 95.0 * (1.0 - yy) + 95.0 * plate + 65.0 * glow + 40.0 * reef
    b = 118.0 + 110.0 * (1.0 - 0.65 * yy) + 75.0 * plate + 45.0 * glow

    if is_fork and step > 755:
        div = min(1.0, (step - 755) / 245.0)
        stripes = 0.5 + 0.5 * np.sin((xx * 24.0 - yy * 16.0) * math.pi)
        tips = np.exp(-((np.sin((xx * 10.0 + yy * 6.0) * math.pi)) ** 2) / 0.12)
        r = (1.0 - 0.75 * div) * r + (0.75 * div) * (40.0 + 185.0 * stripes + 90.0 * tips)
        g = (1.0 - 0.75 * div) * g + (0.75 * div) * (70.0 + 135.0 * tips + 50.0 * stripes)
        b = (1.0 - 0.75 * div) * b + (0.75 * div) * (55.0 + 155.0 * tips)

    rgb = np.stack(
        [
            np.clip(r, 0.0, 255.0).astype(np.uint8),
            np.clip(g, 0.0, 255.0).astype(np.uint8),
            np.clip(b, 0.0, 255.0).astype(np.uint8),
        ],
        axis=-1,
    )
    return Image.fromarray(rgb, mode="RGB")


def build_synthetic_run(
    *,
    is_fork: bool,
    start_step: int = 1,
    end_step: int = 1000,
    sample_every: int = 50,
    norm_every: int = 10,
    lr: float = 1e-4,
    num_groups: int = 32,
) -> dict[str, Any]:
    """Generate deterministic offline telemetry matching real fine-tune shapes and ranges."""
    rng = np.random.default_rng(4201 if is_fork else 42)
    steps: dict[int, dict[str, Any]] = {}
    norms: dict[int, list[float]] = {}
    sample_steps: list[int] = []

    init_step = 0 if start_step == 1 else start_step - 1
    sample_steps.append(init_step)

    def _norm_vec(st: int) -> list[float]:
        base_total = 18.5 * ((max(0, st) / 1000.0) ** 0.68)
        if is_fork and st > init_step:
            extra = 58.0 * ((st - init_step) / max(1.0, float(end_step - init_step))) ** 0.72
            total = base_total + extra
        else:
            total = base_total
        per_group = total / math.sqrt(float(num_groups))
        return [float(per_group * (0.6 + 0.8 * ((g % 7) / 6.0))) for g in range(num_groups)]

    norms[init_step] = _norm_vec(init_step)

    for st in range(start_step, end_step + 1):
        loss_val = float(np.clip(rng.gamma(shape=0.9, scale=0.22), 0.002, 0.95))
        grad_val = float(np.clip(loss_val * 0.14, 0.002, 0.25))
        steps[st] = {"step": st, "loss": loss_val, "lr": float(lr), "grad_norm": grad_val}
        if st % norm_every == 0 or st == end_step:
            norms[st] = _norm_vec(st)
        if st % sample_every == 0 or st == end_step:
            sample_steps.append(st)

    return {
        "dir": None,
        "first_step": start_step,
        "last_step": end_step,
        "lr": float(lr),
        "num_groups": num_groups,
        "steps": steps,
        "norms": norms,
        "sample_files": {},
        "synthetic_sample_steps": sorted(set(sample_steps)),
        "is_fork": is_fork,
    }


def _load_sample_image(run_data: Mapping[str, Any], step: int) -> Image.Image:
    sample_files: Mapping[int, Path] = run_data.get("sample_files") or {}
    path = sample_files.get(step)
    if path is not None:
        with Image.open(path) as im:
            return im.convert("RGB")
    return make_synthetic_sample(step, is_fork=bool(run_data.get("is_fork")))


def _parse_checkpoint_steps(spec: str) -> set[int]:
    steps: set[int] = set()
    for token in str(spec or "").split(","):
        cleaned = token.strip()
        if not cleaned:
            continue
        val = int(cleaned)
        if val > 0:
            steps.add(val)
    return steps


def _save_kept_checkpoint(run: Any, model: Any, optimizer: Any, step: int) -> None:
    """Save a checkpoint via ``ManagedRun.checkpoint`` and place a regular copy under ``kept/``."""
    if run is None or not getattr(run, "dir", None):
        return
    path = Path(run.checkpoint(model, optimizer))
    kept_dir = Path(run.dir) / "kept"
    kept_dir.mkdir(parents=True, exist_ok=True)
    target = kept_dir / f"checkpoint-{int(step)}{path.suffix}"
    if not target.exists():
        tmp = kept_dir / f".checkpoint-{int(step)}.{os.getpid()}.tmp"
        shutil.copyfile(path, tmp)
        os.replace(tmp, target)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Replay recorded or synthetic fine-tune runs into Caliper App.")
    parser.add_argument("--source-dir", type=Path, default=None, help="Recorded run folder with telemetry.jsonl and samples/.")
    parser.add_argument("--fork-source-dir", type=Path, default=None, help="Optional recorded fork folder used when resumed via run.fork.")
    parser.add_argument("--synthetic", action="store_true", help="Stream deterministic synthetic fine-tune data.")
    parser.add_argument("--is-fork", action="store_true", help="Synthetic mode: emit fork run divergence.")
    parser.add_argument("--start-step", type=int, default=1, help="Synthetic mode: first 1-based training step.")
    parser.add_argument("--steps", type=int, default=1000, help="Last 1-based step to replay.")
    parser.add_argument("--sample-every", type=int, default=50, help="Synthetic mode: sample interval.")
    parser.add_argument(
        "--checkpoint-at",
        type=str,
        default="",
        help="Synthetic mode: comma-separated 1-based steps at which to save kept checkpoints for run.fork.",
    )
    parser.add_argument("--lr", type=float, default=None, help="Optional override learning rate.")
    parser.add_argument("--step-delay", type=float, default=0.0, help="Seconds to sleep per step (for live video pacing).")
    parser.add_argument(
        "--sample-delay",
        type=float,
        default=0.035,
        help="Seconds to sleep after each sample so RunConnection's 60 Hz snapshot limiter retains every sample.",
    )
    parser.add_argument("--hold-after", type=float, default=0.0, help="Seconds to stay alive after the last step.")
    args = parser.parse_args(argv)

    os.environ.pop("CALIPER_NETIO", None)

    import torch
    import caliper
    from caliper import _managed

    # Attach Caliper before building run_data so resumed run.fork processes load their checkpoint
    # and populate ``run.step`` and ``run.params`` first.
    model = torch.nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr if args.lr is not None else LEARNING_RATE))
    caliper.watch(model, optimizer, activations=False, groups=False, scene=False)

    run = _managed.current()
    resumed_fork = bool(run is not None and (run.resume or run.parent))

    if args.synthetic:
        is_fork = bool(args.is_fork or resumed_fork)
        start_step = int(args.start_step)
        if resumed_fork and run is not None and run.step is not None:
            start_step = max(start_step, int(run.step) + 1)
        if resumed_fork and run is not None and "lr" in run.params:
            lr_val = float(run.params["lr"])
        elif args.lr is not None:
            lr_val = float(args.lr)
        elif run is not None and "lr" in run.params:
            lr_val = float(run.params["lr"])
        else:
            lr_val = 1e-3 if is_fork else LEARNING_RATE
        run_data = build_synthetic_run(
            is_fork=is_fork,
            start_step=start_step,
            end_step=int(args.steps),
            sample_every=int(args.sample_every),
            lr=lr_val,
        )
    else:
        src = args.fork_source_dir if (resumed_fork and args.fork_source_dir is not None) else args.source_dir
        if src is None:
            raise SystemExit("Pass --source-dir <dir> or --synthetic")
        run_data = load_recorded_run(src)
        if resumed_fork and run is not None and "lr" in run.params:
            run_data["lr"] = float(run.params["lr"])
        elif args.lr is not None:
            run_data["lr"] = float(args.lr)

    initial_lr = float(run_data["lr"])
    optimizer.param_groups[0]["lr"] = initial_lr
    num_groups = int(run_data["num_groups"])
    steps_map: dict[int, dict[str, Any]] = run_data["steps"]
    norms_map: dict[int, list[float]] = run_data["norms"]
    sample_steps_set: set[int] = set(run_data.get("sample_files") or ()) | set(run_data.get("synthetic_sample_steps") or ())
    checkpoint_steps: set[int] = set()
    if args.synthetic and run is not None and not resumed_fork:
        checkpoint_steps = _parse_checkpoint_steps(args.checkpoint_at) | {st for st in sample_steps_set if st > 0}

    first_step = int(run_data["first_step"])
    last_step = min(int(args.steps), int(run_data["last_step"]))

    # Align the Caliper step counter so stamped snapshots match the recorded step numbers.
    init_step = 0 if first_step <= 1 else first_step - 1
    if run is not None and run.resume and run.step is not None:
        caliper._CTL.n = int(run.step)
        if init_step < int(run.step):
            init_step = int(run.step)
    else:
        caliper._CTL.n = init_step

    _prepare_live_views(
        caliper,
        torch,
        num_groups,
        wait_viewer=5.0 if (run is not None and run.link_file) else 0.0,
    )

    norm_columns: list[list[float]] = []
    norm_steps: list[float] = []

    def publish_norms(step: int) -> None:
        vals = norms_map.get(step)
        if not vals:
            return
        norm_columns.append(vals)
        norm_steps.append(float(step))
        matrix, steps_row = format_lora_norms(norm_columns, norm_steps)
        with _immediate_publish(caliper):
            caliper.show(torch.from_numpy(matrix), name="lora_norms", cmap="viridis", rate=0)
            caliper.show(torch.from_numpy(steps_row), name="lora_norm_steps", rate=0)
        caliper.flush(timeout=1.0)

    def publish_sample(step: int) -> None:
        if step not in sample_steps_set:
            return
        img = _load_sample_image(run_data, step)
        arr_256 = resize_rgb_uint8(img, SAMPLE_LIVE_SIZE)
        arr_128 = resize_rgb_uint8(img, SAMPLE_COMPACT_SIZE)
        with _immediate_publish(caliper):
            caliper.show(torch.from_numpy(arr_256), name="sample", rate=0)
            caliper.show(torch.from_numpy(arr_128), name="sample_128", rate=0)
        caliper.flush(timeout=1.0)
        if args.sample_delay > 0.0:
            time.sleep(args.sample_delay)

    def publish_photo(step: int) -> None:
        img = _load_sample_image(run_data, step)
        arr = resize_rgb_uint8(img, PHOTO_LIVE_SIZE)
        with _immediate_publish(caliper):
            caliper.show(torch.from_numpy(arr), name="photo", rate=0)

    try:
        # Publish initial pre-loop sample / norms at init_step (0 for parent, fork boundary for fork).
        pre_sample_steps = sorted(st for st in sample_steps_set if st < first_step)
        for st in pre_sample_steps:
            caliper._CTL.n = st
            publish_sample(st)
            publish_photo(st)
        pre_norm_steps = sorted(st for st in norms_map if st < first_step)
        for st in pre_norm_steps:
            caliper._CTL.n = st
            publish_norms(st)

        caliper._CTL.n = first_step - 1

        for step in range(first_step, last_step + 1):
            if run is not None and run.stopping:
                break
            ev = steps_map.get(step)
            if ev is None:
                continue
            loss_val = float(ev["loss"])
            raw_step_lr = ev.get("lr")
            lr_val = float(optimizer.param_groups[0]["lr"] if raw_step_lr is None else raw_step_lr)
            raw_grad = ev.get("grad_norm")
            grad_val = float(0.0 if raw_grad is None else raw_grad)
            optimizer.param_groups[0]["lr"] = lr_val

            loss_t = model.weight.sum() * 0.0 + loss_val
            loss_t.backward()
            caliper.series(grad_val, "grad_norm")
            optimizer.step()
            caliper.series(float(optimizer.param_groups[0]["lr"]), "lr_used")
            optimizer.zero_grad(set_to_none=True)

            if step in checkpoint_steps:
                _save_kept_checkpoint(run, model, optimizer, step)

            if step in norms_map:
                if step == last_step and args.step_delay == 0.0:
                    time.sleep(0.035)
                publish_norms(step)
            if step in sample_steps_set:
                publish_sample(step)
                if step == first_step or step == last_step:
                    publish_photo(step)

            if run is not None and run.stopping:
                break
            if args.step_delay > 0.0:
                time.sleep(args.step_delay)

        if args.hold_after > 0.0 and not resumed_fork:
            with caliper._CTL.lock:
                caliper._CTL._report_due = True
                caliper._CTL.busy = True
            caliper.step(last_step)
            deadline = time.monotonic() + args.hold_after
            while time.monotonic() < deadline and not (run is not None and run.stopping):
                caliper.step(last_step)
                time.sleep(0.05)
    finally:
        try:
            caliper.flush(timeout=2.0)
        except Exception:
            pass
        server = _current_server(caliper)
        if server is not None:
            try:
                server.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
