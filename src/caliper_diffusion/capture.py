"""One SD 1.5 generation, with real observations and compact exports."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
MODEL_REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
MODEL_LICENSE = "CreativeML OpenRAIL-M"
MODEL_LICENSE_URL = "https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/blob/main/LICENSE"
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
PROMPT = "a coral reef, underwater photograph, soft light"
SEED = 42
STEPS = 50


def configure_environment(root: Path, *, live: bool = False):
    """Keep task caches local and prevent implicit Hub credentials and telemetry."""
    from .live_stream import is_live_enabled

    if os.environ.get("HF_HOME"):
        hf_home = Path(os.environ["HF_HOME"])
    elif (PACKAGE_ROOT.parent / "demo.json").is_file():
        hf_home = PACKAGE_ROOT.parent / "models" / "hf"
    else:
        hf_home = root / ".cache/huggingface"
    settings = {
        "HF_HOME": hf_home,
        "HF_HUB_CACHE": Path(os.environ.get("HF_HUB_CACHE") or (hf_home / "hub")),
        "HF_XET_CACHE": Path(os.environ.get("HF_XET_CACHE") or (hf_home / "xet")),
        "MPLCONFIGDIR": Path(os.environ.get("MPLCONFIGDIR") or (root / "scratch/matplotlib")),
        "TMPDIR": Path(os.environ.get("TMPDIR") or (root / "scratch/tmp")),
        "CALIPER_DATA_DIR": Path(os.environ.get("CALIPER_DATA_DIR") or (root / "scratch/caliper")),
    }
    for key, path in settings.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                      DO_NOT_TRACK="1")
    if is_live_enabled(live):
        os.environ.setdefault("CALIPER_SESSION", "0")
    else:
        os.environ.update(CALIPER_NETIO="0", CALIPER_TEST_NO_WINDOW="1")
    os.environ.pop("HF_TOKEN", None)
    os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)


def is_model_cached(hub_cache: Path | None = None) -> bool:
    """Return whether the pinned model revision is already present in the Hub cache."""
    hub = hub_cache if hub_cache is not None else Path(os.environ["HF_HUB_CACHE"])
    return (hub / f"models--{MODEL.replace('/', '--')}" / "snapshots" / MODEL_REVISION / "model_index.json").exists()


DEMO_ID = "stable-diffusion"


def _demo_receipt_paths(hub_cache: Path | None = None) -> list[Path]:
    """Return candidate Demo Manager receipt paths for the active install or cache."""
    candidates: list[Path] = []
    pkg_parent = PACKAGE_ROOT.resolve().parent
    if hub_cache is None:
        candidates.append(pkg_parent / "demo.json")
        hub_env = os.environ.get("HF_HUB_CACHE")
        hub = Path(hub_env).resolve() if hub_env else None
        hf_home_env = os.environ.get("HF_HOME")
        hf_home = Path(hf_home_env).resolve() if hf_home_env else None
    else:
        hub = Path(hub_cache).resolve()
        hf_home = None
        if hub.is_relative_to(pkg_parent):
            candidates.append(pkg_parent / "demo.json")
    if hub is not None:
        # Demo Manager sets HF_HOME=<demo>/models/hf and HF_HUB_CACHE=<demo>/models/hf/hub.
        if hub.name == "hub" and hub.parent.name == "hf" and hub.parent.parent.name == "models":
            candidates.append(hub.parent.parent.parent / "demo.json")
        elif hub.name == "hf" and hub.parent.name == "models":
            candidates.append(hub.parent.parent / "demo.json")
    if hf_home is not None and hf_home.name == "hf" and hf_home.parent.name == "models":
        candidates.append(hf_home.parent.parent / "demo.json")
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in candidates:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def _load_demo_receipt(hub_cache: Path | None = None) -> tuple[Path, dict] | None:
    """Return the first valid Demo Manager receipt path and payload for this demo."""
    for receipt_path in _demo_receipt_paths(hub_cache):
        if not receipt_path.is_file():
            continue
        try:
            data = json.loads(receipt_path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        receipt_id = data.get("id")
        if receipt_id is not None and receipt_id != DEMO_ID:
            continue
        return receipt_path, data
    return None


def _receipt_accepts_model_license(hub_cache: Path | None = None) -> bool:
    """Return whether a Demo Manager receipt already records acceptance of MODEL_LICENSE."""
    loaded = _load_demo_receipt(hub_cache)
    if loaded is None:
        return False
    _, data = loaded
    licenses = data.get("accepted_licenses")
    return isinstance(licenses, list) and MODEL_LICENSE in licenses


def ensure_model_license(*, accept_license: bool = False, hub_cache: Path | None = None) -> None:
    """Verify CreativeML OpenRAIL-M acceptance before the first-run model download."""
    if is_model_cached(hub_cache):
        return
    if (
        accept_license
        or os.environ.get("CALIPER_ACCEPT_MODEL_LICENSE") == "1"
        or _receipt_accepts_model_license(hub_cache)
    ):
        print(f"Downloading {MODEL} (fp16, ~2.7 GB) under {MODEL_LICENSE}...", file=sys.stderr, flush=True)
        return
    if sys.stdin is not None and sys.stdin.isatty():
        sys.stderr.write(f"Accept {MODEL_LICENSE} ({MODEL_LICENSE_URL}) to download {MODEL} (~2.7 GB)? [y/N]: ")
        sys.stderr.flush()
        line = sys.stdin.readline()
        if line.strip().lower() in ("y", "yes"):
            return
        raise RuntimeError(f"{MODEL_LICENSE} license was not accepted. No model download was attempted.")
    raise RuntimeError(
        f"{MODEL} requires {MODEL_LICENSE} acceptance before first-run download (~2.7 GB). "
        "Run interactively or pass --accept-license."
    )


def mark_demo_models_downloaded() -> None:
    """Record first-run model download completion in a Demo Manager receipt, if present."""
    loaded = _load_demo_receipt()
    if loaded is None or not is_model_cached():
        return
    receipt_path, data = loaded
    try:
        data["models_downloaded"] = True
        licenses = data.get("accepted_licenses")
        if not isinstance(licenses, list):
            licenses = []
            data["accepted_licenses"] = licenses
        if MODEL_LICENSE not in licenses:
            licenses.append(MODEL_LICENSE)
        tmp_path = receipt_path.with_name("demo.json.tmp")
        tmp_path.write_text(json.dumps(data, indent=2) + "\n")
        os.replace(tmp_path, receipt_path)
    except (OSError, ValueError):
        pass


def step_records(timesteps):
    """Preserve PNDM's startup correction as a separate evaluation."""
    values = [int(t) for t in timesteps]
    records = []
    for i, timestep in enumerate(values):
        # Evaluation 2 corrects evaluation 1; evaluation 3 starts inference step 2.
        correction = i == 1 and len(values) > 2 and values[1] == values[2]
        step = 1 if i < 2 else i
        records.append({"evaluation": i + 1, "inference_step": step,
                        "timestep": timestep, "startup_correction": correction})
    return records


def _accelerator_device(torch, *, allow_cuda: bool):
    if allow_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return None


def run(
    root: Path,
    *,
    accept_license: bool = False,
    live: bool = False,
    with_daam: bool = False,
    wait_viewer: float | None = None,
    hold_seconds: float = 0.0,
    no_export: bool = False,
) -> dict:
    from .live_stream import DaamAccumulator, LiveDiffusionStream, extract_words, is_live_enabled

    live_active = is_live_enabled(live)
    if live_active:
        configure_environment(root, live=True)
    else:
        configure_environment(root)
    import numpy as np
    import torch
    from diffusers import StableDiffusionPipeline
    from PIL import Image
    from .caliper_record import write_recording
    from .export import export_bundle
    from .instrumentation import CaptureHooks, predict_x0
    from .report import write_report

    device = _accelerator_device(torch, allow_cuda=live_active)
    if device is None:
        required = "CUDA or MPS" if live_active else "MPS"
        raise RuntimeError(f"{required} GPU is unavailable. No model download or generation was attempted.")
    outputs = (root / "export", root / "proof.png", root / "recording.calrec",
               root / "capture.npz", root / "run.json", root / "final.png")
    if not no_export and any(path.exists() for path in outputs):
        raise FileExistsError("Capture outputs already exist. Choose a new folder with --output DIR or preserve existing files.")

    ensure_model_license(accept_license=accept_license)
    started = time.monotonic()
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL, revision=MODEL_REVISION, variant="fp16", torch_dtype=torch.float16, use_safetensors=True,
        token=False, cache_dir=os.environ["HF_HUB_CACHE"],
    ).to(device)
    mark_demo_models_downloaded()
    if type(pipe.scheduler).__name__ != "PNDMScheduler" or pipe.scheduler.config.prediction_type != "epsilon":
        raise ValueError("The shipped scheduler changed. Review its clean-image estimate before use.")
    # Keep the fp16 checkpoint, but decode the VAE in float32 for stable previews.
    pipe.vae.to(dtype=torch.float32)
    pipe.set_progress_bar_config(disable=True)
    tokenized = pipe.tokenizer(PROMPT, padding="max_length", max_length=77,
                              truncation=True, return_tensors="pt")
    ids = tokenized.input_ids[0].tolist()
    valid = int(tokenized.attention_mask.sum())
    tokens = [{"index": i, "id": token, "text": pipe.tokenizer.decode([token]),
               "role": "padding" if i >= valid else "special" if i in (0, valid - 1) else "prompt"}
              for i, token in enumerate(ids)]
    words = extract_words(tokens, valid)
    word_indices = [word["index"] for word in words]
    frames, clean_latents, timings = [], [], []
    original_step = pipe.scheduler.step
    schedule_records: list[dict] | None = None
    active_stream: LiveDiffusionStream | None = None
    active_capture = None
    active_daam: DaamAccumulator | None = None

    def decode_tensor(latent):
        image = pipe.vae.decode(latent.to(dtype=torch.float32) / pipe.vae.config.scaling_factor,
                                return_dict=False)[0]
        if not torch.isfinite(image).all():
            raise ValueError("Nonfinite VAE image")
        return image

    def decode(latent):
        image = (decode_tensor(latent) / 2 + 0.5).clamp(0, 1)
        pixels = (image[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)
        return Image.fromarray(pixels)

    def scheduler_step(model_output, timestep, sample, *args, **kwargs):
        nonlocal schedule_records
        clean = predict_x0(sample, model_output, pipe.scheduler.alphas_cumprod[int(timestep)])
        clean_latents.append(clean.cpu().numpy()[0])
        full = decode(clean)
        if full.size != (512, 512):
            raise ValueError("Expected a 512 pixel VAE decode")
        x0_128 = np.asarray(full.resize((128, 128), Image.Resampling.LANCZOS))
        frames.append(x0_128)
        if active_stream is not None and active_capture is not None:
            if schedule_records is None:
                schedule_records = step_records(pipe.scheduler.timesteps)
            eval_index = len(frames)
            record = schedule_records[eval_index - 1]
            slab_maps = {name: values[-1] for name, values in active_capture.maps.items()}
            slab_ch = {
                name: {stat_key: stat_vals[-1] for stat_key, stat_vals in group.items()}
                for name, group in active_capture.channel_stats.items()
            }
            attn_step = {path: values[-1] for path, values in active_capture.attention.items()}
            daam_tokens_3d = None
            daam_words_3d = None
            if active_daam is not None:
                daam_tokens_3d = active_daam.current_daam()
                daam_words_3d = daam_tokens_3d[word_indices]
            active_stream.publish_evaluation(
                eval_index,
                inference_step=record["inference_step"],
                timestep=int(timestep),
                startup_correction=record["startup_correction"],
                x0_128=x0_128,
                x0_512=np.asarray(full, dtype=np.uint8),
                slab_maps=slab_maps,
                slab_channel_stats=slab_ch,
                attention=attn_step,
                daam_words_3d=daam_words_3d,
                daam_tokens_3d=daam_tokens_3d,
                daam_word_indices=word_indices if daam_words_3d is not None else None,
            )
        result = original_step(model_output, timestep, sample, *args, **kwargs)
        timings.append(time.monotonic() - started)
        print(f"Evaluation {len(frames)}: timestep {int(timestep)}, elapsed {timings[-1]:.1f}s", flush=True)
        return result

    stream_ctx = (
        LiveDiffusionStream(
            valid_tokens=valid,
            words=words,
            include_slabs=True,
            include_attention=True,
            include_daam=bool(with_daam),
            wait_viewer=wait_viewer,
            hold_seconds=hold_seconds,
        )
        if live_active
        else nullcontext()
    )
    daam_ctx = DaamAccumulator(pipe.unet, valid) if (live_active and with_daam) else nullcontext()

    pipe.scheduler.step = scheduler_step
    try:
        with stream_ctx as stream, torch.inference_mode(), CaptureHooks(pipe.unet) as capture, daam_ctx as daam:
            active_stream = stream if live_active else None
            active_capture = capture
            active_daam = daam if (live_active and with_daam) else None
            # Use pipeline defaults for guidance, scheduler, and the safety checker.
            result = pipe(PROMPT, height=512, width=512, num_inference_steps=STEPS,
                          generator=torch.Generator(device="cpu").manual_seed(SEED),
                          output_type="latent")
            final_tensor, safety = pipe.run_safety_checker(
                decode_tensor(result.images), device, torch.float16,
            )
            final = pipe.image_processor.postprocess(
                final_tensor, output_type="pil",
                do_denormalize=[True] if safety is None else [not value for value in safety],
            )[0]
        maps, stats, attention = capture.arrays()
    finally:
        active_stream = None
        active_capture = None
        active_daam = None
        pipe.scheduler.step = original_step
    records = step_records(pipe.scheduler.timesteps)
    if len(records) != len(frames) or len(frames) != 51:
        raise ValueError("Expected the shipped PNDM schedule with 51 evaluations")
    if no_export:
        summary = {"evaluations": len(frames), "elapsed_seconds": time.monotonic() - started,
                   "live": live_active, "device": device.type}
        print(json.dumps(summary), flush=True)
        return summary
    x0 = np.stack(frames)
    final.save(root / "final.png")
    packages = {name: importlib.metadata.version(name) for name in
                ("torch", "diffusers", "transformers", "caliper", "numpy", "Pillow")}
    metadata = {
        "model": MODEL, "model_revision": MODEL_REVISION,
        "model_license": MODEL_LICENSE, "variant": "fp16", "prompt": PROMPT,
        "seed": SEED, "requested_steps": STEPS, "guidance_scale": 7.5,
        "scheduler": type(pipe.scheduler).__name__, "scheduler_config": dict(pipe.scheduler.config),
        "steps": records, "tokens": tokens[:valid], "conditioning_tokens": tokens, "packages": packages,
        "device": device.type, "unet_dtype": "float16", "vae_dtype": "float32",
        "activation_branch": "conditional", "activation_reduction": "channel L2 norm in float32",
        "channel_std": "population, correction=0", "channel_max": "signed maximum",
        "x0_estimate": "(x_t - sqrt(1-alpha_t) * guided_epsilon_t) / sqrt(alpha_t)",
        "x0_source": "current guided prediction before the PNDM multistep update",
        "x0_decode": "512 by 512 RGB, then Lanczos to 128 by 128",
        "attention_method": "conditional post-softmax probabilities, mean across eight heads",
        "attention_reference": "https://github.com/google/prompt-to-prompt",
        "attention_tokens": "prompt and special positions in atlases; all 77 positions in capture.npz",
        "attention_aggregate": "attention_mean in capture.npz averages all five modules and all 51 evaluations",
        "elapsed_seconds": time.monotonic() - started,
        "evaluation_elapsed_seconds": timings,
        "nsfw_content_detected": safety,
    }
    raw = {f"map/{name}": value for name, value in maps.items()}
    raw.update({f"stats/{name}/{key}": value for name, group in stats.items() for key, value in group.items()})
    raw.update({f"attention/{name}": value for name, value in attention.items()})
    raw["attention_mean"] = np.stack(list(attention.values())).mean(axis=(0, 1))
    raw.update(x0=x0, x0_latents=np.stack(clean_latents))
    np.savez_compressed(root / "capture.npz", **raw)
    (root / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    metadata["caliper"] = write_recording(maps, root / "recording.calrec")
    export_attention = {name: values[:, :valid] for name, values in attention.items()}
    summary = export_bundle(maps, stats, x0, export_attention, metadata, root / "export", root / "proof.png")
    (root / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    write_report(root, metadata, summary)
    print(json.dumps({"evaluations": len(frames), "elapsed_seconds": time.monotonic() - started,
                      "export": "export", "recording": "recording.calrec"}), flush=True)
    return summary


def export_only(root: Path, output: Path) -> dict:
    """Rebuild the website bundle from capture.npz and run.json, without the GPU."""
    import numpy as np
    from .export import export_bundle
    metadata = json.loads((root / "run.json").read_text())
    valid = len(metadata["tokens"])
    with np.load(root / "capture.npz", allow_pickle=False) as raw:
        maps = {key[4:]: raw[key] for key in raw.files if key.startswith("map/")}
        stats: dict[str, dict] = {}
        for key in raw.files:
            if key.startswith("stats/"):
                name, statistic = key[6:].rsplit("/", 1)
                stats.setdefault(name, {})[statistic] = raw[key]
        attention = {key[10:]: raw[key][:, :valid] for key in raw.files if key.startswith("attention/")}
        x0 = raw["x0"]
    return export_bundle(maps, stats, x0, attention, metadata, output, output.parent / f"{output.name}-proof.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, default=None, metavar="DIR",
                        help="write capture outputs into DIR (defaults to the current folder)")
    parser.add_argument("--accept-license", action="store_true",
                        help="accept the CreativeML OpenRAIL-M license for the first-run model download")
    parser.add_argument("--export-only", type=Path, metavar="DIR",
                        help="rebuild the website bundle into the empty directory DIR from capture.npz")
    parser.add_argument("--live", action="store_true",
                        help="stream per-evaluation activations, attention, and previews over Caliper")
    parser.add_argument("--with-daam", action="store_true",
                        help="also accumulate and stream DAAM word attribution maps during a live run")
    parser.add_argument("--wait-viewer", type=float, default=None, metavar="SECONDS",
                        help="wait up to SECONDS for a viewer to attach before evaluation 1")
    parser.add_argument("--hold-seconds", type=float, default=0.0, metavar="SECONDS",
                        help="keep the live stream open for SECONDS after evaluation 51")
    parser.add_argument("--no-export", action="store_true",
                        help="skip writing capture.npz, recording.calrec, and offline export files")
    args = parser.parse_args(argv)
    try:
        if args.export_only:
            print(json.dumps(export_only(Path.cwd(), args.export_only.resolve())), flush=True)
            return
        if args.output is not None:
            target = args.output.resolve()
        elif os.environ.get("CALIPER_RUN_DIR"):
            target = (Path(os.environ["CALIPER_RUN_DIR"]) / "capture").resolve()
        else:
            target = Path.cwd()
        target.mkdir(parents=True, exist_ok=True)
        extra: dict = {}
        if args.live:
            extra["live"] = True
        if args.with_daam:
            extra["with_daam"] = True
        if args.wait_viewer is not None:
            extra["wait_viewer"] = args.wait_viewer
        if args.hold_seconds:
            extra["hold_seconds"] = args.hold_seconds
        if args.no_export:
            extra["no_export"] = True
        run(target, accept_license=args.accept_license, **extra)
    except (RuntimeError, ValueError, FileExistsError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
