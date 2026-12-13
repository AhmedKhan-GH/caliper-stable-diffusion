"""Record a LoRA fine-tune of Stable Diffusion 1.5 and a fork of it, for the Caliper website.

The training follows the diffusers v0.43.0 example
``examples/text_to_image/train_text_to_image_lora.py`` with the parameters of its README: LoRA rank 4
(alpha 4, gaussian initialization, on ``to_q``, ``to_k``, ``to_v`` and ``to_out.0``), AdamW (betas 0.9
and 0.999, weight decay 1e-2, epsilon 1e-8), a constant learning rate of 1e-4 with no warmup, batch 1,
a 512 px random crop and random flip, gradient clipping at 1.0, epsilon prediction with an MSE loss, and
seed 42.

The recording differs from the example in three ways, each for a stated reason:

- It trains in fp32. The example uses fp16 mixed precision on CUDA. The base weights load from the
  fp16 files of the attribution recording and upcast exactly.
- The random state of each step comes from ``(seed, step)``. A fork thus sees the same image, crop,
  flip, noise and timestep as its parent at every step, and differs only by its parameters.
- Samples use the generation of the landing page (50 steps, guidance 7.5, a CPU generator with seed 42)
  instead of the example's 30 validation steps, so that the first sample is the page's reef image.

The script is an ordinary Caliper training script. ``caliper.watch(unet, optimizer)`` registers the
parameter ``lr``, publishes the series ``loss`` and ``lr``, and makes each optimizer step the checkpoint
of the run. Started as a managed run (``CALIPER_RUN_DIR`` set), it also resumes a fork from
``CALIPER_RUN_RESUME`` with the values of ``CALIPER_RUN_PARAMS``. The approved ``fork_step`` parameter
or ``FORK_AT`` selects an exact checkpoint. The parent saves it before the weights change and retains
a hard link in ``kept/`` for the app's scheduled fork.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import time
from typing import Sequence

import numpy as np
from PIL import Image

if __package__ in (None, ""):
    _SRC_DIR = str(Path(__file__).resolve().parents[1])
    if _SRC_DIR not in sys.path:
        sys.path.insert(0, _SRC_DIR)
    from caliper_diffusion.capture import (
        MODEL,
        MODEL_REVISION,
        PROMPT,
        SEED,
        STEPS,
        _accelerator_device,
        configure_environment,
        ensure_model_license,
        mark_demo_models_downloaded,
    )
    from caliper_diffusion.noaa import NoaaDownloadError, resolve_noaa_dir as resolve_data_dir
else:
    from .capture import (
        MODEL,
        MODEL_REVISION,
        PROMPT,
        SEED,
        STEPS,
        _accelerator_device,
        configure_environment,
        ensure_model_license,
        mark_demo_models_downloaded,
    )
    from .noaa import NoaaDownloadError, resolve_noaa_dir as resolve_data_dir

ROOT = Path(__file__).resolve().parents[2]
CAPTION = "a coral reef, underwater photograph"
RANK = 4
LEARNING_RATE = 1e-4
RESOLUTION = 512
MAX_GRAD_NORM = 1.0
GUIDANCE = 7.5
NORM_EVERY = 10
DEFAULT_STEPS = 1000
SAMPLE_LIVE_SIZE = 256
SAMPLE_COMPACT_SIZE = 128
PHOTO_LIVE_SIZE = 128
PHOTO_RATE_HZ = 2.0
LIVE_SNAPSHOT_VIEWS: tuple[str, ...] = (
    "sample",
    "sample_128",
    "photo",
    "lora_norms",
    "lora_norm_steps",
)


def _writable_array(values: np.ndarray, dtype) -> np.ndarray:
    """Return a contiguous, writable NumPy array so torch.from_numpy emits no warnings."""
    array = np.ascontiguousarray(values, dtype=dtype)
    if not array.flags.writeable:
        array = array.copy()
    return array


def resize_rgb_uint8(image: Image.Image, size: int) -> np.ndarray:
    """Resize a PIL image with Lanczos filtering into a writable (size, size, 3) uint8 RGB array."""
    resized = image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    return _writable_array(np.asarray(resized, dtype=np.uint8), np.uint8)


def pixels_to_photo(pixels, size: int = PHOTO_LIVE_SIZE) -> np.ndarray:
    """Convert a (3, H, W) tensor in [-1, 1] into a writable (size, size, 3) uint8 RGB array."""
    arr = pixels.detach().to("cpu", non_blocking=False).numpy()
    rgb = np.rint((np.clip(arr, -1.0, 1.0) + 1.0) * 127.5).astype(np.uint8)
    rgb = _writable_array(np.transpose(rgb, (1, 2, 0)), np.uint8)
    return resize_rgb_uint8(Image.fromarray(rgb, mode="RGB"), size)


def format_lora_norms(
    norm_columns: Sequence[Sequence[float]],
    norm_steps: Sequence[int | float],
) -> tuple[np.ndarray, np.ndarray]:
    """Pack accumulated LoRA norms into (num_groups, num_cols) and (1, num_cols) float32 arrays."""
    if not norm_columns:
        raise ValueError("norm_columns must contain at least one column")
    if len(norm_columns) != len(norm_steps):
        raise ValueError("norm_columns and norm_steps must have the same length")
    matrix = _writable_array(np.asarray(norm_columns, dtype=np.float32).T, np.float32)
    steps_row = _writable_array(np.asarray([norm_steps], dtype=np.float32), np.float32)
    return matrix, steps_row


def _current_server(caliper_mod):
    server = getattr(caliper_mod, "_server", None)
    if server is None or getattr(server, "closed", False):
        return None
    return server


def _immediate_publish(caliper_mod):
    server = _current_server(caliper_mod)
    ring = getattr(server, "ring", None)
    immediate = getattr(ring, "immediate_publish", None)
    return immediate() if callable(immediate) else nullcontext()


def _viewer_attached(caliper_mod) -> bool:
    for route in getattr(caliper_mod, "_routes", ()):
        transport = getattr(route, "transport", None)
        if transport is None:
            continue
        if getattr(transport, "n_attached", 0) > 0 or transport.attached():
            return True
    return False


def _views_subscribed(server, names: Sequence[str]) -> bool:
    ring = getattr(server, "ring", None)
    if ring is None or not hasattr(ring, "views"):
        return False
    is_native = hasattr(server, "nio")
    lock = getattr(ring, "lock", None)

    def _groups_ready() -> bool:
        for name in names:
            view = ring.views.get(name)
            if view is None or not view.groups:
                return False
            if is_native and not all(group.__dict__.get("gid") is not None for group in view.groups.values()):
                return False
        return True

    if lock is not None:
        with lock:
            ready = _groups_ready()
    else:
        ready = _groups_ready()
    if not ready:
        return False
    stats_fn = getattr(server, "stats", None)
    if callable(stats_fn):
        try:
            conns = stats_fn().get("connections") or []
        except Exception:
            conns = []
        attached = [conn for conn in conns if isinstance(conn, dict) and conn.get("attached")]
        if attached and not all(int(conn.get("subscriptions", 0)) >= len(names) for conn in attached):
            return False
    return True


def _prepare_live_views(
    caliper_mod,
    torch_mod,
    num_groups: int,
    *,
    wait_viewer: float = 0.0,
    wait_subscribe: float = 1.5,
) -> bool:
    """Register live snapshot views and wait for RunConnection subscriptions before step 0."""
    server = _current_server(caliper_mod)
    if server is None:
        return False
    if wait_viewer > 0.0:
        deadline = time.monotonic() + wait_viewer
        while not _viewer_attached(caliper_mod) and time.monotonic() < deadline:
            time.sleep(0.01)
    if not _viewer_attached(caliper_mod):
        return False
    ring = getattr(server, "ring", None)
    existing = set(getattr(ring, "views", ()))
    templates = (
        ("sample", torch_mod.zeros((SAMPLE_LIVE_SIZE, SAMPLE_LIVE_SIZE, 3), dtype=torch_mod.uint8), {}),
        ("sample_128", torch_mod.zeros((SAMPLE_COMPACT_SIZE, SAMPLE_COMPACT_SIZE, 3), dtype=torch_mod.uint8), {}),
        ("photo", torch_mod.zeros((PHOTO_LIVE_SIZE, PHOTO_LIVE_SIZE, 3), dtype=torch_mod.uint8), {"rate": PHOTO_RATE_HZ}),
        ("lora_norms", torch_mod.zeros((max(1, int(num_groups)), 1), dtype=torch_mod.float32), {"cmap": "viridis"}),
        ("lora_norm_steps", torch_mod.zeros((1, 1), dtype=torch_mod.float32), {}),
    )
    with _immediate_publish(caliper_mod):
        for view_name, template, extra in templates:
            if view_name in existing:
                continue
            caliper_mod.show(template, name=view_name, rate=extra.get("rate", 0),
                             **({k: v for k, v in extra.items() if k != "rate"}))
    if ring is not None and wait_subscribe > 0.0:
        deadline = time.monotonic() + wait_subscribe
        while time.monotonic() < deadline:
            if _views_subscribed(server, LIVE_SNAPSHOT_VIEWS):
                return True
            time.sleep(0.01)
    return _views_subscribed(server, LIVE_SNAPSHOT_VIEWS)


def load_images(folder: Path) -> list[Image.Image]:
    """Load the training photos in file order, as RGB."""
    files = sorted(folder.glob("*.jpg"))
    if not files:
        raise FileNotFoundError(
            f"No .jpg files in {folder}; pass --noaa-dir DIR with the photos from finetune/noaa-photos.json."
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


def register_fork_checkpoint(caliper, run, model, optimizer) -> None:
    """Retain the approved fork boundary before its optimizer update."""
    if run is None or run.parent:
        return
    fork_at = int(os.environ.get("FORK_AT") or run.params.get("fork_step") or 0)
    if not fork_at:
        return

    def fork_checkpoint(opt, *_):
        if caliper._CTL.n == fork_at:
            path = Path(run.checkpoint(model, opt))
            kept = Path(run.dir) / "kept"
            kept.mkdir(exist_ok=True)
            try:
                os.link(path, kept / path.name)
            except FileExistsError:
                pass  # The automatic history can already contain this exact boundary.
            print(json.dumps({"event": "checkpoint", "step": fork_at, "path": str(path)}), flush=True)

    optimizer.register_step_pre_hook(fork_checkpoint)


def _training_device(torch, run):
    is_fork = run is not None and bool(run.parent or run.resume)
    return _accelerator_device(torch, allow_cuda=not is_fork) or torch.device("cpu")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Record a LoRA fine-tune of Stable Diffusion 1.5.")
    parser.add_argument(
        "--data", "--noaa-dir",
        type=Path,
        default=None,
        help="Local NOAA JPEG directory for offline use (default: automatic download).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS,
        help="Last 1-based step of the run.",
    )
    parser.add_argument("--sample-every", type=int, default=50)
    parser.add_argument("--accept-license", action="store_true",
                        help="accept the CreativeML OpenRAIL-M license for the first-run model download")
    args = parser.parse_args(argv)

    try:
        photo_dir = resolve_data_dir(args.data)
    except NoaaDownloadError as exc:
        parser.exit(1, f"error: {exc}\n")
    configure_environment(ROOT)
    os.environ.pop("CALIPER_NETIO", None)          # a managed run serves its stream
    run_dir = Path(os.environ["CALIPER_RUN_DIR"])
    images = load_images(photo_dir)

    import torch
    import torch.nn.functional as F
    from diffusers import DDPMScheduler, StableDiffusionPipeline
    from peft import LoraConfig

    import caliper
    from caliper import _managed

    run = _managed.current()
    device = _training_device(torch, run)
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

    caliper.watch(unet, optimizer, activations=False, groups=False, scene=False)
    start = (run.step if run is not None and run.resume else 0) or 1

    register_fork_checkpoint(caliper, run, unet, optimizer)

    with torch.no_grad():
        ids = tokenizer(CAPTION, padding="max_length", max_length=tokenizer.model_max_length,
                        truncation=True, return_tensors="pt").input_ids.to(device)
        encoder_states = text_encoder(ids)[0]
    groups = lora_groups(unet)
    _prepare_live_views(
        caliper,
        torch,
        len(groups),
        wait_viewer=3.0 if (run is not None and run.link_file) else 0.0,
    )
    samples = run_dir / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    log = open(run_dir / "telemetry.jsonl", "a", buffering=1)
    norm_columns: list[list[float]] = []
    norm_steps: list[float] = []
    last_photo_t = -float("inf")

    def publish_norms(step: int) -> None:
        values = update_norms(torch, groups)
        log.write(json.dumps({"event": "norms", "step": step, "norms": values}) + "\n")
        if not values:
            return
        norm_columns.append(values)
        norm_steps.append(float(step))
        matrix, steps_row = format_lora_norms(norm_columns, norm_steps)
        with _immediate_publish(caliper):
            caliper.show(torch.from_numpy(matrix), name="lora_norms", cmap="viridis", rate=0)
            caliper.show(torch.from_numpy(steps_row), name="lora_norm_steps", rate=0)
        caliper.flush(timeout=1.0)

    def publish_photo(pixels, *, force: bool = False) -> None:
        nonlocal last_photo_t
        now = time.perf_counter()
        if not force and (now - last_photo_t) < (1.0 / PHOTO_RATE_HZ):
            return
        photo_arr = pixels_to_photo(pixels, PHOTO_LIVE_SIZE)
        if force:
            with _immediate_publish(caliper):
                caliper.show(torch.from_numpy(photo_arr), name="photo", rate=PHOTO_RATE_HZ)
        else:
            caliper.show(torch.from_numpy(photo_arr), name="photo", rate=PHOTO_RATE_HZ)
        last_photo_t = now

    def sample(step: int) -> None:
        unet.eval()
        t0 = time.perf_counter()
        with torch.no_grad():
            image = pipe(PROMPT, num_inference_steps=STEPS, guidance_scale=GUIDANCE,
                         generator=torch.Generator("cpu").manual_seed(SEED)).images[0]
        image.save(samples / f"step-{step:04d}.jpg", quality=92)
        sample_256 = resize_rgb_uint8(image, SAMPLE_LIVE_SIZE)
        sample_128 = resize_rgb_uint8(image, SAMPLE_COMPACT_SIZE)
        with _immediate_publish(caliper):
            caliper.show(torch.from_numpy(sample_256), name="sample", rate=0)
            caliper.show(torch.from_numpy(sample_128), name="sample_128", rate=0)
        caliper.flush(timeout=1.0)
        unet.train()
        log.write(json.dumps({"event": "sample", "step": step, "sec": round(time.perf_counter() - t0, 2)}) + "\n")

    try:
        log.write(json.dumps({"event": "start", "run": run.id if run else None, "parent": run.parent if run else None,
                              "device": device.type,
                              "start": start, "steps": args.steps, "lr": optimizer.param_groups[0]["lr"],
                              "groups": list(groups), "images": len(images), "caption": CAPTION}) + "\n")

        if start == 1:
            sample(0)
            publish_norms(0)
        else:
            if start % args.sample_every != 0:
                sample(start - 1)
            if start % NORM_EVERY != 0:
                publish_norms(start - 1)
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
            caliper.series(float(used_lr), "lr_used")
            optimizer.zero_grad(set_to_none=True)
            publish_photo(pixels, force=(step == start or step % NORM_EVERY == 0))
            log.write(json.dumps({"event": "step", "step": step, "loss": float(loss.detach()), "lr": used_lr,
                                  "grad_norm": float(grad_norm), "t": int(timestep), "image": idx, **crop,
                                  "sec": round(time.perf_counter() - t0, 3)}) + "\n")
            if step % NORM_EVERY == 0:
                publish_norms(step)
            if step % args.sample_every == 0:
                sample(step)
        log.write(json.dumps({"event": "end", "step": args.steps}) + "\n")
    finally:
        log.close()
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
