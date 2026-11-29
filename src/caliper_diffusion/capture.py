"""One SD 1.5 generation, with real observations and compact exports."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import time

MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
MODEL_REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
PROMPT = "a coral reef, underwater photograph, soft light"
SEED = 42
STEPS = 50


def configure_environment(root: Path):
    """Keep task caches local and prevent implicit Hub credentials and telemetry."""
    settings = {
        "HF_HOME": root / ".cache/huggingface",
        "HF_HUB_CACHE": root / ".cache/huggingface/hub",
        "HF_XET_CACHE": root / ".cache/huggingface/xet",
        "MPLCONFIGDIR": root / "scratch/matplotlib",
        "TMPDIR": root / "scratch/tmp",
        "CALIPER_DATA_DIR": root / "scratch/caliper",
    }
    for key, path in settings.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                      DO_NOT_TRACK="1", CALIPER_NETIO="0", CALIPER_TEST_NO_WINDOW="1")
    os.environ.pop("HF_TOKEN", None)
    os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)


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


def run(root: Path) -> dict:
    configure_environment(root)
    import numpy as np
    import torch
    from diffusers import StableDiffusionPipeline
    from PIL import Image
    from .caliper_record import write_recording
    from .export import export_bundle
    from .instrumentation import CaptureHooks, predict_x0
    from .report import write_report

    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS GPU is unavailable. No model download or generation was attempted.")
    outputs = (root / "export", root / "proof.png", root / "recording.calrec",
               root / "capture.npz", root / "run.json", root / "final.png")
    if any(path.exists() for path in outputs):
        raise FileExistsError("Capture outputs already exist. Preserve them before a new run.")

    started = time.monotonic()
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL, revision=MODEL_REVISION, variant="fp16", torch_dtype=torch.float16, use_safetensors=True,
        token=False, cache_dir=os.environ["HF_HUB_CACHE"],
    ).to("mps")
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
    frames, clean_latents, timings = [], [], []
    original_step = pipe.scheduler.step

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
        clean = predict_x0(sample, model_output, pipe.scheduler.alphas_cumprod[int(timestep)])
        clean_latents.append(clean.cpu().numpy()[0])
        full = decode(clean)
        if full.size != (512, 512):
            raise ValueError("Expected a 512 pixel VAE decode")
        frames.append(np.asarray(full.resize((128, 128), Image.Resampling.LANCZOS)))
        result = original_step(model_output, timestep, sample, *args, **kwargs)
        timings.append(time.monotonic() - started)
        print(f"Evaluation {len(frames)}: timestep {int(timestep)}, elapsed {timings[-1]:.1f}s", flush=True)
        return result

    pipe.scheduler.step = scheduler_step
    try:
        with torch.inference_mode(), CaptureHooks(pipe.unet) as capture:
            # Use pipeline defaults for guidance, scheduler, and the safety checker.
            result = pipe(PROMPT, height=512, width=512, num_inference_steps=STEPS,
                          generator=torch.Generator(device="cpu").manual_seed(SEED),
                          output_type="latent")
            final_tensor, safety = pipe.run_safety_checker(
                decode_tensor(result.images), torch.device("mps"), torch.float16,
            )
            final = pipe.image_processor.postprocess(
                final_tensor, output_type="pil",
                do_denormalize=[True] if safety is None else [not value for value in safety],
            )[0]
        maps, stats, attention = capture.arrays()
    finally:
        pipe.scheduler.step = original_step
    records = step_records(pipe.scheduler.timesteps)
    if len(records) != len(frames) or len(frames) != 51:
        raise ValueError("Expected the shipped PNDM schedule with 51 evaluations")
    x0 = np.stack(frames)
    final.save(root / "final.png")
    packages = {name: importlib.metadata.version(name) for name in
                ("torch", "diffusers", "transformers", "caliper", "numpy", "Pillow")}
    metadata = {
        "model": MODEL, "model_revision": MODEL_REVISION,
        "model_license": "CreativeML OpenRAIL-M", "variant": "fp16", "prompt": PROMPT,
        "seed": SEED, "requested_steps": STEPS, "guidance_scale": 7.5,
        "scheduler": type(pipe.scheduler).__name__, "scheduler_config": dict(pipe.scheduler.config),
        "steps": records, "tokens": tokens[:valid], "conditioning_tokens": tokens, "packages": packages,
        "device": "mps", "unet_dtype": "float16", "vae_dtype": "float32",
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-only", type=Path, metavar="DIR",
                        help="rebuild the website bundle into the empty directory DIR from capture.npz")
    args = parser.parse_args()
    try:
        if args.export_only:
            print(json.dumps(export_only(Path.cwd(), args.export_only.resolve())), flush=True)
            return
        run(Path.cwd())
    except (RuntimeError, ValueError, FileExistsError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
