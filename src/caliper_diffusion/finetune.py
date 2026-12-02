"""Record a LoRA fine-tune of Stable Diffusion 1.5 and a fork of it, for the Caliper website.

The training follows the diffusers v0.43.0 example
``examples/text_to_image/train_text_to_image_lora.py`` with the parameters of its README: LoRA rank 4
(alpha 4, gaussian initialization, on ``to_q``, ``to_k``, ``to_v`` and ``to_out.0``), AdamW (betas 0.9
and 0.999, weight decay 1e-2, epsilon 1e-8), a constant learning rate of 1e-4 with no warmup, batch 1,
a 512 px random crop and random flip, gradient clipping at 1.0, epsilon prediction with an MSE loss, and
seed 42.

The recording differs from the example in three ways, each for a stated reason:

- It trains in fp32 on MPS. The README uses fp16 mixed precision on CUDA. The base weights load from the
  fp16 files of the attribution recording and upcast exactly.
- The random state of each step comes from ``(seed, step)``. A fork thus sees the same image, crop,
  flip, noise and timestep as its parent at every step, and differs only by its parameters.
- Samples use the generation of the landing page (50 steps, guidance 7.5, a CPU generator with seed 42)
  instead of the example's 30 validation steps, so that the first sample is the page's reef image.

The script is an ordinary Caliper training script. ``caliper.watch(unet, optimizer)`` registers the
parameter ``lr``, publishes the series ``loss`` and ``lr``, and makes each optimizer step the checkpoint
of the run. Started as a managed run (``CALIPER_RUN_DIR`` set), it also resumes a fork from
``CALIPER_RUN_RESUME`` with the values of ``CALIPER_RUN_PARAMS``. ``FORK_AT`` stands in for the app's
``run.fork`` request: at that step the parent writes ``checkpoint-<step>.pt`` through
``ManagedRun.checkpoint``, the function of the ``caliper.checkpoint`` action, before the weights change.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image

from .capture import (
    MODEL,
    MODEL_REVISION,
    PROMPT,
    SEED,
    STEPS,
    configure_environment,
    ensure_model_license,
    mark_demo_models_downloaded,
)

ROOT = Path(__file__).resolve().parents[2]
CAPTION = "a coral reef, underwater photograph"
RANK = 4
LEARNING_RATE = 1e-4
RESOLUTION = 512
MAX_GRAD_NORM = 1.0
GUIDANCE = 7.5
NORM_EVERY = 10


def load_images(folder: Path) -> list[Image.Image]:
    """Load the training photos in file order, as RGB."""
    files = sorted(folder.glob("*.jpg"))
    if not files:
        raise FileNotFoundError(
            f"no .jpg files in {folder}; place the 24 NOAA photos from finetune/noaa-photos.json there or pass --data DIR"
        )
    return [Image.open(f).convert("RGB") for f in files]


def step_generator(torch, step: int):
    """The CPU generator of one training step: the same for a parent and its fork."""
    return torch.Generator().manual_seed(SEED * 1_000_003 + step)


def image_index(torch, step: int, count: int) -> int:
    """The photo of a 1-based step: a fresh permutation of the photos in each epoch."""
    epoch, pos = divmod(step - 1, count)
    perm = torch.randperm(count, generator=torch.Generator().manual_seed(SEED * 1000 + epoch))
    return int(perm[pos])


def to_pixels(torch, img: Image.Image, g):
    """Resize the shorter side to 512, random-crop 512, random-flip and scale to [-1, 1]."""
    w, h = img.size
    s = RESOLUTION / min(w, h)
    img = img.resize((max(RESOLUTION, round(w * s)), max(RESOLUTION, round(h * s))), Image.BILINEAR)
    width, height = img.size
    top = int(torch.randint(0, height - RESOLUTION + 1, (1,), generator=g))
    left = int(torch.randint(0, width - RESOLUTION + 1, (1,), generator=g))
    img = img.crop((left, top, left + RESOLUTION, top + RESOLUTION))
    flip = bool(torch.rand(1, generator=g).item() < 0.5)
    if flip:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return (x - 0.5) / 0.5, {"top": top, "left": left, "flip": flip}


def lora_groups(unet) -> dict[str, list]:
    """The LoRA layers of each attention, keyed like ``down_blocks.0.attentions.0/attn1``."""
    groups: dict[str, list] = {}
    for name, module in unet.named_modules():
        if hasattr(module, "lora_A") and "default" in getattr(module, "lora_A", {}):
            head, _, tail = name.partition(".transformer_blocks.")
            attn = tail.split(".")[1] if "." in tail else tail
            groups.setdefault(f"{head}/{attn}", []).append(module)
    return groups


def update_norms(torch, groups: dict[str, list]) -> list[float]:
    """The Frobenius norm of the LoRA update ``scale * B @ A`` of each group, over its layers."""
    out = []
    with torch.no_grad():
        for modules in groups.values():
            total = 0.0
            for m in modules:
                a = m.lora_A["default"].weight.float()
                b = m.lora_B["default"].weight.float()
                total += float((m.scaling["default"] * (b @ a)).pow(2).sum())
            out.append(total ** 0.5)
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Record a LoRA fine-tune of Stable Diffusion 1.5.")
    parser.add_argument("--data", type=Path, default=ROOT / "finetune/data/noaa")
    parser.add_argument("--steps", type=int, required=True, help="Last 1-based step of the run.")
    parser.add_argument("--sample-every", type=int, default=50)
    parser.add_argument("--accept-license", action="store_true",
                        help="accept the CreativeML OpenRAIL-M license for the first-run model download")
    args = parser.parse_args(argv)

    configure_environment(ROOT)
    os.environ.pop("CALIPER_NETIO", None)          # a managed run serves its stream
    run_dir = Path(os.environ["CALIPER_RUN_DIR"])
    fork_at = int(os.environ.get("FORK_AT") or 0)
    images = load_images(args.data)

    import torch
    import torch.nn.functional as F
    from diffusers import DDPMScheduler, StableDiffusionPipeline
    from peft import LoraConfig

    import caliper
    from caliper import _managed

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ensure_model_license(accept_license=args.accept_license)
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL, revision=MODEL_REVISION, variant="fp16", torch_dtype=torch.float32, use_safetensors=True,
        safety_checker=None, requires_safety_checker=False,
        token=False, cache_dir=os.environ["HF_HUB_CACHE"])
    pipe.set_progress_bar_config(disable=True)
    noise_scheduler = DDPMScheduler.from_pretrained(
        MODEL, revision=MODEL_REVISION, subfolder="scheduler",
        token=False, cache_dir=os.environ["HF_HUB_CACHE"])
    mark_demo_models_downloaded()
    unet, vae, text_encoder, tokenizer = pipe.unet, pipe.vae, pipe.text_encoder, pipe.tokenizer
    for m in (unet, vae, text_encoder):
        m.requires_grad_(False)
    torch.manual_seed(SEED)                         # the gaussian LoRA initialization of every run
    unet.add_adapter(LoraConfig(r=RANK, lora_alpha=RANK, init_lora_weights="gaussian",
                                target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    pipe.to(device)
    params = [p for p in unet.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, betas=(0.9, 0.999), weight_decay=1e-2, eps=1e-8)

    caliper.watch(unet, optimizer)
    run = _managed.current()
    start = (run.step if run is not None and run.resume else 0) or 1

    if fork_at:
        def fork_checkpoint(opt, *_):
            if caliper._CTL.n == fork_at:
                path = run.checkpoint(unet, opt)
                print(json.dumps({"event": "checkpoint", "step": fork_at, "path": path}), flush=True)
        optimizer.register_step_pre_hook(fork_checkpoint)

    with torch.no_grad():
        ids = tokenizer(CAPTION, padding="max_length", max_length=tokenizer.model_max_length,
                        truncation=True, return_tensors="pt").input_ids.to(device)
        encoder_states = text_encoder(ids)[0]
    groups = lora_groups(unet)
    samples = run_dir / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    log = open(run_dir / "telemetry.jsonl", "a", buffering=1)
    log.write(json.dumps({"event": "start", "run": run.id if run else None, "parent": run.parent if run else None,
                          "start": start, "steps": args.steps, "lr": optimizer.param_groups[0]["lr"],
                          "groups": list(groups), "images": len(images), "caption": CAPTION}) + "\n")

    def sample(step: int) -> None:
        unet.eval()
        t0 = time.perf_counter()
        with torch.no_grad():
            image = pipe(PROMPT, num_inference_steps=STEPS, guidance_scale=GUIDANCE,
                         generator=torch.Generator("cpu").manual_seed(SEED)).images[0]
        image.save(samples / f"step-{step:04d}.jpg", quality=92)
        unet.train()
        log.write(json.dumps({"event": "sample", "step": step, "sec": round(time.perf_counter() - t0, 2)}) + "\n")

    if start == 1:
        sample(0)
        log.write(json.dumps({"event": "norms", "step": 0, "norms": update_norms(torch, groups)}) + "\n")
    unet.train()
    for step in range(start, args.steps + 1):
        t0 = time.perf_counter()
        g = step_generator(torch, step)
        idx = image_index(torch, step, len(images))
        pixels, crop = to_pixels(torch, images[idx], g)
        with torch.no_grad():
            dist = vae.encode(pixels[None].to(device)).latent_dist
            latents = dist.mean + dist.std * torch.randn(dist.mean.shape, generator=g).to(device)
            latents = latents * vae.config.scaling_factor
        noise = torch.randn(latents.shape, generator=g).to(device)
        timestep = torch.randint(0, noise_scheduler.config.num_train_timesteps, (1,), generator=g).to(device)
        noisy = noise_scheduler.add_noise(latents, noise, timestep)
        pred = unet(noisy, timestep, encoder_states).sample
        loss = F.mse_loss(pred.float(), noise.float(), reduction="mean")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM)
        caliper.series(grad_norm.detach(), "grad_norm")
        optimizer.step()
        used_lr = optimizer.param_groups[0]["lr"]
        optimizer.zero_grad(set_to_none=True)
        log.write(json.dumps({"event": "step", "step": step, "loss": float(loss.detach()), "lr": used_lr,
                              "grad_norm": float(grad_norm), "t": int(timestep), "image": idx, **crop,
                              "sec": round(time.perf_counter() - t0, 3)}) + "\n")
        if step % NORM_EVERY == 0:
            log.write(json.dumps({"event": "norms", "step": step, "norms": update_norms(torch, groups)}) + "\n")
        if step % args.sample_every == 0:
            sample(step)
    log.write(json.dumps({"event": "end", "step": args.steps}) + "\n")
    log.close()


if __name__ == "__main__":
    main()
