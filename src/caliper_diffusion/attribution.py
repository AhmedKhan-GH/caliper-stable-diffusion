"""Word attribution for the reef generation, following DAAM (Tang et al., ACL 2023).

The procedure copies the reference implementation, castorini/daam (`trace.py` and `heatmap.py`):

1. Every cross-attention layer (`attn2`) gives its post-softmax probabilities. The conditional half of the
   classifier-free guidance batch is kept, as one map per head and token.
2. Each (layer, head) map is summed over every U-Net evaluation.
3. Each sum is scaled up to the 64 by 64 latent with bicubic interpolation and clamped at zero, as in
   `compute_global_heat_map`. Maps at factor 8, the 8 by 8 mid block, are skipped, as in the reference hook.
4. The (layer, head) maps are averaged. Tokens from SOS to EOS are kept, and a word's map is the mean of its tokens.

The cumulative maps apply the same formula to the evaluations up to each step. They are a display of DAAM's own
aggregate as it accumulates, not a separate method.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
import json
import math
import os
from pathlib import Path
import time
from types import MethodType

import numpy as np

LATENT_HW = 4096  # 64 by 64 for SD 1.5 at 512 pixels, as `latent_hw` in the reference.
SKIPPED_FACTOR = 8  # The reference hook ignores maps whose spatial factor is 8.
REFERENCE = "https://github.com/castorini/daam"


def factor_of(side: int) -> int:
    """The reference's spatial factor: sqrt(latent_hw // (height * width))."""
    return int(math.sqrt(LATENT_HW // (side * side)))


def daam_global(sums: dict[str, np.ndarray]) -> np.ndarray:
    """DAAM's global heat map from per-layer sums of shape (heads, tokens, side, side).

    Returns (tokens, 64, 64) in float32.
    """
    import torch
    import torch.nn.functional as F

    side_out = int(math.sqrt(LATENT_HW))
    merges = []
    for value in sums.values():
        if factor_of(value.shape[-1]) == SKIPPED_FACTOR:
            continue
        for head in value:
            heat = torch.from_numpy(np.ascontiguousarray(head, dtype=np.float32)).unsqueeze(1)
            # The clamping fixes bicubic undershoot, as in the reference.
            merges.append(F.interpolate(heat, size=(side_out, side_out), mode="bicubic").clamp_(min=0))
    if not merges:
        raise ValueError("No cross-attention maps outside the skipped factor")
    return torch.stack(merges, dim=0).mean(0)[:, 0].numpy()


class AttributionHooks(AbstractContextManager):
    """Observe the conditional per-head probabilities of all 16 cross-attention layers."""

    def __init__(self, unet, tokens: int):
        self.unet = unet
        self.tokens = tokens
        self.maps: dict[str, list[np.ndarray]] = {}
        self.seen: set[str] = set()
        self.original = []
        self.handles = []

    def _start(self, *_args, **_kwargs):
        self.seen.clear()

    def _end(self, *_args):
        if self.seen != set(self.maps):
            raise ValueError("One or more cross-attention hooks did not fire")

    def __enter__(self):
        from diffusers.models.attention_processor import AttnProcessor

        for name, module in self.unet.named_modules():
            if not name.endswith("attn2"):
                continue
            self.maps[name] = []
            original = module.get_attention_scores
            self.original.append((module, module.processor, original))

            def scores(attn, query, key, attention_mask=None, *, path=name, delegate=original):
                probabilities = delegate(query, key, attention_mask)
                if path in self.seen:
                    raise ValueError(f"Duplicate attention in one evaluation: {path}")
                heads = attn.heads
                batch, pixels, context = probabilities.shape
                side = math.isqrt(pixels)
                if batch != 2 * heads or context != 77 or side * side != pixels:
                    raise ValueError(f"{path}: unexpected attention shape {tuple(probabilities.shape)}")
                # head_to_batch_dim is batch-major, so the second block of heads is the conditional prompt.
                conditional = probabilities.detach()[heads:, :, :self.tokens].float()
                maps = conditional.permute(0, 2, 1).reshape(heads, self.tokens, side, side).cpu().numpy()
                if not np.isfinite(maps).all():
                    raise ValueError("Nonfinite cross-attention")
                self.maps[path].append(maps)
                self.seen.add(path)
                return probabilities

            # Diffusers' own explicit processor exposes the probabilities, which pass on unchanged.
            module.set_processor(AttnProcessor())
            module.get_attention_scores = MethodType(scores, module)
        if len(self.maps) != 16:
            self.__exit__(None, None, None)
            raise ValueError("Expected 16 cross-attention layers in the SD 1.5 U-Net")
        self.handles.append(self.unet.register_forward_pre_hook(self._start))
        self.handles.append(self.unet.register_forward_hook(self._end))
        return self

    def arrays(self) -> dict[str, np.ndarray]:
        """Per layer: (evaluations, heads, tokens, side, side) in float32."""
        return {name: np.stack(values) for name, values in self.maps.items()}

    def __exit__(self, *_exc):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        for module, processor, scores in self.original:
            module.set_processor(processor)
            module.get_attention_scores = scores
        self.original.clear()
        return False


def cumulative_daam(maps: dict[str, np.ndarray]) -> np.ndarray:
    """DAAM over the evaluations up to each one: (evaluations, tokens, 64, 64)."""
    sums = {name: np.cumsum(value, axis=0, dtype=np.float32) for name, value in maps.items()}
    count = next(iter(sums.values())).shape[0]
    return np.stack([daam_global({name: value[e] for name, value in sums.items()}) for e in range(count)])


def run(
    root: Path,
    *,
    output: Path | None = None,
    accept_license: bool = False,
    live: bool = False,
    wait_viewer: float | None = None,
    hold_seconds: float = 0.0,
) -> dict:
    from .capture import (
        MODEL,
        MODEL_REVISION,
        PROMPT,
        SEED,
        STEPS,
        configure_environment,
        ensure_model_license,
        mark_demo_models_downloaded,
        step_records,
    )
    from .live_stream import LiveDiffusionStream, extract_words, is_live_enabled

    live_active = is_live_enabled(live)
    if live_active:
        configure_environment(root, live=True)
    else:
        configure_environment(root)
    import torch
    from diffusers import StableDiffusionPipeline
    from PIL import Image
    from .instrumentation import predict_x0

    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS GPU is unavailable. No generation was attempted.")
    if output is not None:
        out = output.resolve()
    elif os.environ.get("CALIPER_RUN_DIR"):
        out = (Path(os.environ["CALIPER_RUN_DIR"]) / "attribution").resolve()
    else:
        out = root / "attribution"
    if out.exists():
        raise FileExistsError(f"{out} already exists. Preserve it or pass --output DIR with a new path.")
    ensure_model_license(accept_license=accept_license)
    out.mkdir(parents=True)

    started = time.monotonic()
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL, revision=MODEL_REVISION, variant="fp16", torch_dtype=torch.float16, use_safetensors=True,
        token=False, cache_dir=os.environ["HF_HUB_CACHE"],
    ).to("mps")
    mark_demo_models_downloaded()
    if type(pipe.scheduler).__name__ != "PNDMScheduler" or pipe.scheduler.config.prediction_type != "epsilon":
        raise ValueError("The shipped scheduler changed. Review the clean-image estimate before use.")
    pipe.vae.to(dtype=torch.float32)
    pipe.set_progress_bar_config(disable=True)
    tokenized = pipe.tokenizer(PROMPT, padding="max_length", max_length=77, truncation=True, return_tensors="pt")
    valid = int(tokenized.attention_mask.sum())
    ids = tokenized.input_ids[0].tolist()[:valid]
    tokens = [pipe.tokenizer.decode([token]) for token in ids]
    if valid != len(pipe.tokenizer.tokenize(PROMPT)) + 2:
        raise ValueError("Valid tokens must run from SOS to EOS, as the reference keeps them")
    words = extract_words(tokens, valid)
    word_indices = [word["index"] for word in words]

    frames, timings = [], []
    original_step = pipe.scheduler.step
    schedule_records: list[dict] | None = None
    running_sums: dict[str, np.ndarray] = {}
    active_stream: LiveDiffusionStream | None = None
    active_hooks: AttributionHooks | None = None

    def scheduler_step(model_output, timestep, sample, *args, **kwargs):
        nonlocal schedule_records
        clean = predict_x0(sample, model_output, pipe.scheduler.alphas_cumprod[int(timestep)])
        image = pipe.vae.decode(clean.float() / pipe.vae.config.scaling_factor, return_dict=False)[0]
        image = (image / 2 + 0.5).clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy()
        full = Image.fromarray((image * 255).round().astype(np.uint8))
        x0_512 = np.asarray(full)
        frames.append(x0_512)  # the full 512 px decode, so the website image stays sharp
        if active_stream is not None and active_hooks is not None:
            if schedule_records is None:
                schedule_records = step_records(pipe.scheduler.timesteps)
            eval_index = len(frames)
            record = schedule_records[eval_index - 1]
            for layer_name, layer_maps in active_hooks.maps.items():
                latest = layer_maps[-1]
                prev = running_sums.get(layer_name)
                running_sums[layer_name] = latest.copy() if prev is None else (prev + latest)
            daam_tokens_3d = daam_global(running_sums)
            daam_words_3d = daam_tokens_3d[word_indices]
            x0_128 = np.asarray(full.resize((128, 128), Image.Resampling.LANCZOS))
            active_stream.publish_evaluation(
                eval_index,
                inference_step=record["inference_step"],
                timestep=int(timestep),
                startup_correction=record["startup_correction"],
                x0_128=x0_128,
                x0_512=x0_512,
                daam_words_3d=daam_words_3d,
                daam_tokens_3d=daam_tokens_3d,
                daam_word_indices=word_indices,
            )
        result = original_step(model_output, timestep, sample, *args, **kwargs)
        timings.append(time.monotonic() - started)
        print(f"Evaluation {len(frames)}: timestep {int(timestep)}, elapsed {timings[-1]:.1f}s", flush=True)
        return result

    stream_ctx = (
        LiveDiffusionStream(
            valid_tokens=valid,
            words=words,
            include_slabs=False,
            include_attention=False,
            include_daam=True,
            wait_viewer=wait_viewer,
            hold_seconds=hold_seconds,
        )
        if live_active
        else nullcontext()
    )

    pipe.scheduler.step = scheduler_step
    try:
        with stream_ctx as stream, torch.inference_mode(), AttributionHooks(pipe.unet, valid) as hooks:
            active_stream = stream if live_active else None
            active_hooks = hooks
            # The same call as the main capture, so the reef matches demo 1.
            result = pipe(PROMPT, height=512, width=512, num_inference_steps=STEPS,
                          generator=torch.Generator(device="cpu").manual_seed(SEED), output_type="latent")
            decoded = pipe.vae.decode(result.images.to(dtype=torch.float32) / pipe.vae.config.scaling_factor,
                                      return_dict=False)[0]
            checked, safety = pipe.run_safety_checker(decoded, torch.device("mps"), torch.float16)
            final = pipe.image_processor.postprocess(
                checked, output_type="pil",
                do_denormalize=[True] if safety is None else [not value for value in safety],
            )[0]
        maps = hooks.arrays()
    finally:
        active_stream = None
        active_hooks = None
        pipe.scheduler.step = original_step
    records = step_records(pipe.scheduler.timesteps)
    if len(frames) != 51 or len(records) != 51:
        raise ValueError("Expected the shipped PNDM schedule with 51 evaluations")
    final.save(out / "final.png")

    cumulative = cumulative_daam(maps)
    layers = [{"name": name, "side": int(value.shape[-1]), "factor": factor_of(value.shape[-1]),
               "used": factor_of(value.shape[-1]) != SKIPPED_FACTOR} for name, value in maps.items()]
    np.savez_compressed(out / "raw.npz", x0=np.stack(frames), daam_cumulative=cumulative,
                        **{f"attention/{name}": value.astype(np.float16) for name, value in maps.items()})
    metadata = {
        "model": MODEL, "model_revision": MODEL_REVISION, "prompt": PROMPT, "seed": SEED,
        "generator": "torch.Generator(device='cpu')", "requested_steps": STEPS, "guidance_scale": 7.5,
        "evaluations": records, "tokens": tokens, "words": words, "layers": layers,
        "method": "DAAM global heat map", "reference": REFERENCE,
        "procedure": ["conditional half of each attn2 post-softmax map, per head and token",
                      "sum over U-Net evaluations for each (layer, head)",
                      "bicubic upsample to 64 by 64, clamp at zero",
                      "skip factor 8 (the 8 by 8 mid block), as the reference hook does",
                      "mean over (layer, head)"],
        "cumulative": "the same formula over evaluations 1 to e, for each evaluation e",
        "attention_dtype_on_disk": "float16 in raw.npz; aggregation ran in float32 before saving",
        "x0": "clean estimate before the PNDM update, VAE in float32, 512 by 512",
        "elapsed_seconds": time.monotonic() - started, "evaluation_elapsed_seconds": timings,
    }
    (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    write_proof(out, final, cumulative[-1], words)
    return {"evaluations": len(frames), "words": [w["text"] for w in words],
            "elapsed_seconds": round(metadata["elapsed_seconds"], 1)}


def write_proof(out: Path, image, final_maps: np.ndarray, words: list[dict]):
    """One overlay per word, normalized and scaled to the image as `expand_image` in the reference."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    import torch.nn.functional as F

    fig, axes = plt.subplots(1, len(words) + 1, figsize=(2.4 * (len(words) + 1), 2.6))
    axes[0].imshow(image)
    axes[0].set_title("final", fontsize=9)
    for ax, word in zip(axes[1:], words):
        heat = torch.from_numpy(final_maps[word["index"]])[None, None]
        heat = F.interpolate(heat, size=image.size[::-1], mode="bicubic")[0, 0]
        heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
        ax.imshow(image)
        ax.imshow(heat.numpy(), cmap="jet", alpha=0.5)
        ax.set_title(word["text"], fontsize=9)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "proof.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--output", type=Path, default=None, metavar="DIR",
                        help="write attribution outputs into new folder DIR (defaults to ./attribution)")
    parser.add_argument("--accept-license", action="store_true",
                        help="accept the CreativeML OpenRAIL-M license for the first-run model download")
    parser.add_argument("--export-web", type=Path, metavar="DIR",
                        help="write the website bundle into the empty directory DIR from attribution/")
    parser.add_argument("--live", action="store_true",
                        help="stream per-evaluation DAAM maps and x0 previews over Caliper")
    parser.add_argument("--wait-viewer", type=float, default=None, metavar="SECONDS",
                        help="wait up to SECONDS for a viewer to attach before evaluation 1")
    parser.add_argument("--hold-seconds", type=float, default=0.0, metavar="SECONDS",
                        help="keep the live stream open for SECONDS after evaluation 51")
    args = parser.parse_args(argv)
    try:
        if args.export_web:
            print(json.dumps(export_web(Path.cwd(), args.export_web.resolve())), flush=True)
            return
        extra: dict = {}
        if args.live:
            extra["live"] = True
        if args.wait_viewer is not None:
            extra["wait_viewer"] = args.wait_viewer
        if args.hold_seconds:
            extra["hold_seconds"] = args.hold_seconds
        print(json.dumps(run(Path.cwd(), output=args.output, accept_license=args.accept_license, **extra)),
              flush=True)
    except (RuntimeError, ValueError, FileExistsError) as exc:
        raise SystemExit(str(exc)) from exc



def export_web(root: Path, output: Path) -> dict:
    """Write the compact website bundle for demo 3 into the empty directory `output`.

    `maps.bin` holds uint8 codes in C order (evaluation, word, row, column), 51 x 7 x 64 x 64. Each map is the
    cumulative DAAM map of that word up to that evaluation, min-max normalized as `expand_image` normalizes for
    display. `bundle.json` keeps every map's raw minimum and maximum, so absolute values can be rebuilt.
    """
    import hashlib
    from PIL import Image

    metadata = json.loads((root / "attribution/run.json").read_text())
    with np.load(root / "attribution/raw.npz", allow_pickle=False) as raw:
        cumulative, x0 = raw["daam_cumulative"], raw["x0"]
    words = metadata["words"]
    maps = cumulative[:, [w["index"] for w in words]].astype(np.float32)
    low, high = maps.min(axis=(2, 3)), maps.max(axis=(2, 3))
    normalized = (maps - low[..., None, None]) / (high - low + 1e-8)[..., None, None]
    codes = np.round(normalized * 255).astype(np.uint8)

    output.mkdir(parents=True, exist_ok=False)
    (output / "maps.bin").write_bytes(codes.tobytes(order="C"))
    columns, size = 8, x0.shape[1]
    rows = -(-len(x0) // columns)
    atlas = np.zeros((rows * size, columns * size, 3), np.uint8)
    for i, frame in enumerate(x0):
        r, c = divmod(i, columns)
        atlas[r * size:(r + 1) * size, c * size:(c + 1) * size] = frame
    Image.fromarray(atlas).save(output / "frames.jpg", quality=88, optimize=True)
    Image.open(root / "attribution/final.png").convert("RGB").save(output / "final.jpg", quality=90, optimize=True)

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    bundle = {
        "prompt": metadata["prompt"], "model": metadata["model"], "seed": metadata["seed"],
        "method": metadata["method"], "reference": metadata["reference"], "procedure": metadata["procedure"],
        "cumulative": metadata["cumulative"],
        "words": [{"text": w["text"], "token_index": w["index"]} for w in words],
        "evaluations": metadata["evaluations"],
        "maps": {"file": "maps.bin", "dtype": "uint8", "shape": list(codes.shape),
                 "order": "evaluation, word, row, column (row 0 is the top of the image)",
                 "normalization": "per map min-max to 0..255, as DAAM's expand_image normalizes for display",
                 "raw_min": np.round(low, 9).tolist(), "raw_max": np.round(high, 9).tolist(),
                 "sha256": digest(output / "maps.bin")},
        "frames": {"file": "frames.jpg", "tile": size, "columns": columns, "rows": rows, "count": len(x0),
                   "content": metadata["x0"], "sha256": digest(output / "frames.jpg")},
        "final": {"file": "final.jpg", "size": 512, "sha256": digest(output / "final.jpg")},
    }
    (output / "bundle.json").write_text(json.dumps(bundle, indent=1) + "\n")
    return {"bytes": sum(p.stat().st_size for p in output.iterdir()), "shape": list(codes.shape)}


if __name__ == "__main__":
    main()
