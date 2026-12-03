"""Export the recorded fine-tune and its fork as the website bundle of the Native Workspace section.

The bundle holds every step's telemetry of both runs (loss, learning rate, gradient norm, timestep and
photo), the LoRA update norms of each attention every 10 steps, the samples as one sprite sheet per run,
the training photos as one sprite strip, and the photos' sources and licenses.

Usage: ``python -m caliper_diffusion.export_finetune <runs dir> <out dir> [--size 384]``
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageOps

from .capture import MODEL, MODEL_REVISION, PROMPT, SEED, STEPS
from .noaa import NoaaDownloadError, load_photos, resolve_noaa_dir


def read_run(folder: Path) -> dict:
    """Read one run's telemetry.jsonl into columns."""
    start, steps, norms, samples, end = None, [], [], [], None
    for line in (folder / "telemetry.jsonl").read_text().splitlines():
        e = json.loads(line)
        kind = e["event"]
        if kind == "start":
            start = e
        elif kind == "step":
            steps.append(e)
        elif kind == "norms":
            norms.append(e)
        elif kind == "sample":
            samples.append(e)
        elif kind == "end":
            end = e
    if start is None or end is None:
        raise ValueError(f"{folder} holds no finished run")
    steps.sort(key=lambda e: e["step"])
    return {
        "start": start["start"], "end": end["step"], "groups": start["groups"],
        "step": [e["step"] for e in steps],
        "loss": [round(e["loss"], 6) for e in steps],
        "lr": [e["lr"] for e in steps],
        "grad_norm": [round(e["grad_norm"], 6) for e in steps],
        "t": [e["t"] for e in steps],
        "image": [e["image"] for e in steps],
        "norm_step": [e["step"] for e in norms],
        "norms": [[round(v, 6) for v in e["norms"]] for e in norms],
        "sample_step": [e["step"] for e in samples],
        "step_sec_median": sorted(e["sec"] for e in steps)[len(steps) // 2],
    }


def sprite(files: list[Path], size: int, out: Path) -> dict:
    """Tile square images into a near-square grid, in order, and save it as JPEG."""
    cols = math.ceil(math.sqrt(len(files)))
    rows = math.ceil(len(files) / cols)
    sheet = Image.new("RGB", (cols * size, rows * size))
    for k, f in enumerate(files):
        img = ImageOps.fit(Image.open(f).convert("RGB"), (size, size), Image.LANCZOS)
        sheet.paste(img, ((k % cols) * size, (k // cols) * size))
    sheet.save(out, quality=86, optimize=True, progressive=True)
    return {"file": out.name, "cols": cols, "rows": rows, "size": size, "count": len(files)}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Export the fine-tune bundle for the website.")
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--photo-size", type=int, default=160)
    parser.add_argument("--noaa-dir", type=Path, default=None,
                        help="Local NOAA JPEG directory for offline use (default: automatic download).")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    runs = {name: read_run(args.runs / name) for name in ("parent", "fork")}
    parent, fork = runs["parent"], runs["fork"]
    at = fork["start"]
    # The fork redoes step `at` from the parent's checkpoint, so up to `at - 1` the two runs are one run.
    if fork["step"][0] != at:
        raise ValueError("the fork does not start at its checkpoint step")
    for name, run in runs.items():
        files = [args.runs / name / "samples" / f"step-{s:04d}.jpg" for s in run["sample_step"]]
        run["samples"] = sprite(files, args.size, args.out / f"samples-{name}.jpg")

    photos = load_photos()
    try:
        photo_dir = resolve_noaa_dir(args.noaa_dir)
    except NoaaDownloadError as exc:
        parser.exit(1, f"error: {exc}\n")
    photo_files = [photo_dir / p["file"] for p in photos]
    strip = sprite(photo_files, args.photo_size, args.out / "photos.jpg")

    bundle = {
        "model": MODEL, "model_revision": MODEL_REVISION,
        "procedure": "diffusers v0.43.0 examples/text_to_image/train_text_to_image_lora.py, README parameters",
        "lora": {"rank": 4, "alpha": 4, "init": "gaussian", "targets": ["to_q", "to_k", "to_v", "to_out.0"]},
        "optimizer": {"name": "AdamW", "betas": [0.9, 0.999], "weight_decay": 1e-2, "eps": 1e-8,
                      "max_grad_norm": 1.0, "schedule": "constant"},
        "batch": 1, "resolution": 512, "seed": SEED, "device": "mps", "dtype": "float32",
        "caption": "a coral reef, underwater photograph",
        "sample": {"prompt": PROMPT, "steps": STEPS, "guidance": 7.5, "seed": SEED, "generator": "cpu"},
        "fork": {"at": at, "parent_lr": parent["lr"][0], "lr": fork["lr"][0],
                 "how": "run.fork: the parent's caliper.checkpoint at the step, then the fork with "
                        "CALIPER_RUN_RESUME and CALIPER_RUN_PARAMS {\"lr\": ...}"},
        "groups": parent["groups"],
        "runs": runs,
        "photos": {**strip, "items": [{k: p[k] for k in ("title", "license", "credit", "source")}
                                      for p in photos]},
    }
    (args.out / "bundle.json").write_text(json.dumps(bundle, separators=(",", ":")))
    print(json.dumps({"out": str(args.out), "parent_steps": len(parent["step"]), "fork_steps": len(fork["step"]),
                      "parent_samples": parent["samples"]["count"], "fork_samples": fork["samples"]["count"],
                      "bytes": {p.name: p.stat().st_size for p in sorted(args.out.iterdir())}}))


if __name__ == "__main__":
    main()
