"""Live per-evaluation Caliper streaming for Stable Diffusion 1.5 inference."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
import math
import os
from pathlib import Path
import secrets
import sys
import time
from types import MethodType
from typing import Mapping, Sequence

import numpy as np

from .architecture import SLABS, SLABS_PACKED_SHAPE, pack_slabs

ATTENTION_MODULE_VIEWS: tuple[tuple[str, str], ...] = (
    ("down_blocks.2.attentions.0.transformer_blocks.0.attn2", "attn/down2.0"),
    ("down_blocks.2.attentions.1.transformer_blocks.0.attn2", "attn/down2.1"),
    ("up_blocks.1.attentions.0.transformer_blocks.0.attn2", "attn/up1.0"),
    ("up_blocks.1.attentions.1.transformer_blocks.0.attn2", "attn/up1.1"),
    ("up_blocks.1.attentions.2.transformer_blocks.0.attn2", "attn/up1.2"),
)
ATTENTION_VIEW_NAMES: tuple[str, ...] = tuple(view for _, view in ATTENTION_MODULE_VIEWS)
_ATTENTION_PATH_TO_VIEW: dict[str, str] = dict(ATTENTION_MODULE_VIEWS)

_TEMP_FLAGS = (
    os.O_WRONLY
    | os.O_CREAT
    | os.O_EXCL
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)


def is_live_enabled(live: bool = False) -> bool:
    """Return whether live Caliper streaming is enabled via flag or environment."""
    return bool(
        live
        or os.environ.get("CALIPER_LIVE") == "1"
        or os.environ.get("CALIPER_RUN_DIR")
    )


def extract_words(tokens: Sequence[dict | str], valid: int) -> list[dict]:
    """Return content words between SOS and EOS, matching attribution.py."""
    words: list[dict] = []
    for index in range(1, max(1, int(valid) - 1)):
        item = tokens[index]
        text = item["text"] if isinstance(item, dict) else str(item)
        if any(char.isalnum() for char in text):
            words.append({"index": index, "text": text})
    return words


def map_attention_views(attention: Mapping[str, np.ndarray]) -> list[tuple[str, np.ndarray]]:
    """Map the five 16 by 16 cross-attention module paths to canonical view names."""
    if all(path in attention for path, _ in ATTENTION_MODULE_VIEWS):
        return [(view_name, attention[path]) for path, view_name in ATTENTION_MODULE_VIEWS]
    keys = sorted(attention)
    if len(keys) == len(ATTENTION_VIEW_NAMES):
        mapped: list[tuple[str, np.ndarray]] = []
        used_names: set[str] = set()
        for key, fallback in zip(keys, ATTENTION_VIEW_NAMES):
            view_name = _ATTENTION_PATH_TO_VIEW.get(key, fallback)
            if view_name in used_names:
                view_name = fallback
            used_names.add(view_name)
            mapped.append((view_name, attention[key]))
        return mapped
    return [(_ATTENTION_PATH_TO_VIEW.get(key, f"attn/{key}"), attention[key]) for key in keys]


def _writable_array(values: np.ndarray, dtype) -> np.ndarray:
    """Return a contiguous, writable NumPy array so torch.from_numpy emits no warnings."""
    array = np.ascontiguousarray(values, dtype=dtype)
    if not array.flags.writeable:
        array = array.copy()
    return array


def _holder_device_and_scope(caliper, torch, *, platform: str | None = None):
    """Return the holder tensor device and allocation context manager."""
    plat = sys.platform if platform is None else platform
    cuda_pool = getattr(getattr(caliper, "_programs", None), "_cuda_pool", None)
    if plat == "linux" and torch.cuda.is_available() and callable(cuda_pool):
        device = torch.device("cuda")
        return device, cuda_pool(device)
    if torch.backends.mps.is_available():
        return torch.device("mps"), nullcontext()
    return torch.device("cpu"), nullcontext()


def _write_link_file(path: str | Path, url: str) -> None:
    """Write the live server URL atomically with mode 0600, matching caliper._managed."""
    target = os.path.abspath(os.fspath(path))
    folder, base = os.path.split(target)
    os.makedirs(folder, exist_ok=True)
    payload = (url + "\n").encode("utf-8")
    for _ in range(8):
        tmp = os.path.join(folder, f".{base}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
        try:
            fd = os.open(tmp, _TEMP_FLAGS, 0o600)
            break
        except FileExistsError:
            continue
    else:
        raise FileExistsError(f"no new temporary file name beside {target}")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class DaamAccumulator(AbstractContextManager):
    """Accumulate per-head conditional cross-attention sums on all 16 attn2 layers for live DAAM."""

    def __init__(self, unet, tokens: int) -> None:
        self.unet = unet
        self.tokens = int(tokens)
        self.sums: dict[str, np.ndarray | None] = {}
        self.seen: set[str] = set()
        self.original: list[tuple] = []
        self.handles: list = []

    def _start(self, *_args, **_kwargs) -> None:
        self.seen.clear()

    def _end(self, *_args) -> None:
        if self.seen != set(self.sums):
            raise ValueError("One or more DAAM cross-attention hooks did not fire")

    def __enter__(self) -> "DaamAccumulator":
        from diffusers.models.attention_processor import AttnProcessor

        for name, module in self.unet.named_modules():
            if not name.endswith("attn2"):
                continue
            self.sums[name] = None
            original_processor = module.processor
            original_scores = module.get_attention_scores
            self.original.append((module, original_processor, original_scores))

            def scores(attn, query, key, attention_mask=None, *, path=name, delegate=original_scores):
                probabilities = delegate(query, key, attention_mask)
                if path in self.seen:
                    raise ValueError(f"Duplicate DAAM attention in one evaluation: {path}")
                heads = attn.heads
                batch, pixels, context = probabilities.shape
                side = math.isqrt(pixels)
                if batch != 2 * heads or context != 77 or side * side != pixels:
                    raise ValueError(f"{path}: unexpected attention shape {tuple(probabilities.shape)}")
                conditional = probabilities.detach()[heads:, :, : self.tokens].float()
                maps = conditional.permute(0, 2, 1).reshape(heads, self.tokens, side, side).cpu().numpy()
                if not np.isfinite(maps).all():
                    raise ValueError("Nonfinite cross-attention")
                previous = self.sums[path]
                self.sums[path] = maps if previous is None else (previous + maps)
                self.seen.add(path)
                return probabilities

            if not isinstance(original_processor, AttnProcessor):
                module.set_processor(AttnProcessor())
            module.get_attention_scores = MethodType(scores, module)
        if len(self.sums) != 16:
            self.__exit__(None, None, None)
            raise ValueError("Expected 16 cross-attention layers in the SD 1.5 U-Net")
        self.handles.append(self.unet.register_forward_pre_hook(self._start))
        self.handles.append(self.unet.register_forward_hook(self._end))
        return self

    def current_daam(self) -> np.ndarray:
        """Compute cumulative DAAM (tokens, 64, 64) float32 over evaluations completed so far."""
        from .attribution import daam_global

        if any(value is None for value in self.sums.values()):
            raise RuntimeError("No U-Net evaluation has accumulated DAAM sums yet")
        return daam_global({name: value for name, value in self.sums.items() if value is not None})

    def __exit__(self, *_exc) -> bool:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        for module, processor, scores in reversed(self.original):
            module.set_processor(processor)
            module.get_attention_scores = scores
        self.original.clear()
        return False


class LiveDiffusionStream(AbstractContextManager):
    """Stream U-Net slabs, attention, x0 previews, and DAAM maps live over Caliper."""

    def __init__(
        self,
        *,
        valid_tokens: int,
        words: Sequence[dict | str] | None = None,
        include_slabs: bool = True,
        include_attention: bool = True,
        include_daam: bool = False,
        wait_viewer: float | None = None,
        hold_seconds: float = 0.0,
        link_file: str | Path | None = None,
    ) -> None:
        self.valid_tokens = int(valid_tokens)
        if self.valid_tokens < 1:
            raise ValueError("valid_tokens must be at least 1")
        word_entries = list(words or ())
        self.word_labels: list[str] = [
            entry["text"] if isinstance(entry, dict) else str(entry) for entry in word_entries
        ]
        self.word_indices: list[int] = [
            int(entry["index"]) if isinstance(entry, dict) and "index" in entry else index
            for index, entry in enumerate(word_entries)
        ]
        self.include_slabs = bool(include_slabs)
        self.include_attention = bool(include_attention)
        self.include_daam = bool(include_daam)
        env_link = os.environ.get("CALIPER_RUN_LINK_FILE") or None
        self.link_file: str | Path | None = link_file if link_file is not None else env_link
        if wait_viewer is None:
            self.wait_viewer = 3.0 if self.link_file else 0.0
        else:
            self.wait_viewer = max(0.0, float(wait_viewer))
        self.hold_seconds = max(0.0, float(hold_seconds))
        self.server = None
        self.last_evaluation = 0
        self._caliper = None
        self._torch = None
        self._holder = None
        self._watch = None
        self._stop_action = None
        self._stop_requested = False
        self._offered = False
        self._closed = False
        self._last_snapshot_state: dict[str, object] | None = None

    @property
    def stop_requested(self) -> bool:
        """Return whether a viewer invoked the caliper.stop action."""
        return self._stop_requested

    def expected_views(self) -> tuple[str, ...]:
        """Return the view names published by this stream configuration."""
        names: list[str] = []
        if self.include_slabs:
            names.extend(slab["name"] for slab in SLABS)
            names.append("slabs_packed")
            names.append("slab_stats")
        if self.include_attention:
            names.extend(ATTENTION_VIEW_NAMES)
            names.append("attn/mean")
        names.extend(("x0", "x0_full", "eval_meta", "timestep"))
        if self.include_daam:
            if self.word_labels:
                names.append("daam_words")
            names.append("daam_tokens")
            if self.word_labels:
                names.append("daam_ranges")
        return tuple(names)

    def _immediate(self):
        ring = getattr(self.server, "ring", None)
        immediate = getattr(ring, "immediate_publish", None)
        return immediate() if callable(immediate) else nullcontext()

    def _viewer_attached(self) -> bool:
        if self._caliper is None:
            return False
        for route in getattr(self._caliper, "_routes", ()):
            transport = getattr(route, "transport", None)
            if transport is None:
                continue
            if getattr(transport, "n_attached", 0) > 0 or transport.attached():
                return True
        return False

    def _subscription_count(self) -> int:
        ring = getattr(self.server, "ring", None)
        if ring is None:
            return 0
        with ring.lock:
            view_subs = sum(len(group.subs) for view in ring.views.values() for group in view.groups.values())
            series_subs = sum(1 for series in ring.series.values() if series.watched)
            return view_subs + series_subs

    def _has_subscribers(self) -> bool:
        return self._subscription_count() > 0

    def _handle_stop(self) -> str:
        self._stop_requested = True
        ctl = getattr(self._caliper, "_CTL", None)
        release = getattr(ctl, "_release", None)
        if callable(release):
            release()
        return f"stopping at evaluation {self.last_evaluation}"

    def pre_offer(self) -> bool:
        """Offer every configured view with initial zero tensors when a viewer is attached."""
        if self.server is None or self.server.closed or not self._viewer_attached():
            return False
        caliper = self._caliper
        torch = self._torch
        with self._immediate():
            if self.include_slabs:
                for slab in SLABS:
                    zeros = torch.zeros((slab["res"], slab["res"]), dtype=torch.float32)
                    caliper.show(zeros, name=slab["name"], cmap="viridis", vmin=0.0, vmax=1e-6, rate=0)
                caliper.show(
                    torch.zeros(SLABS_PACKED_SHAPE, dtype=torch.float32),
                    name="slabs_packed",
                    rate=0,
                )
                caliper.show(
                    torch.zeros((len(SLABS), 6), dtype=torch.float32),
                    name="slab_stats",
                    rate=0,
                    items="slabs",
                )
            if self.include_attention:
                attn_zeros = torch.zeros((self.valid_tokens * 16, 16), dtype=torch.float32)
                for view_name in (*ATTENTION_VIEW_NAMES, "attn/mean"):
                    caliper.show(attn_zeros, name=view_name, cmap="viridis", rate=0)
            caliper.show(torch.zeros((128, 128, 3), dtype=torch.uint8), name="x0", rate=0)
            caliper.show(torch.zeros((512, 512, 3), dtype=torch.uint8), name="x0_full", rate=0)
            caliper.show(torch.zeros((1, 4), dtype=torch.float32), name="eval_meta", rate=0)
            if self.include_daam:
                if self.word_labels:
                    caliper.show(
                        torch.zeros((len(self.word_labels) * 64, 64), dtype=torch.float32),
                        name="daam_words",
                        cmap="viridis",
                        rate=0,
                    )
                    caliper.show(
                        torch.zeros((len(self.word_labels), 3), dtype=torch.float32),
                        name="daam_ranges",
                        rate=0,
                        items="words",
                    )
                caliper.show(
                    torch.zeros((self.valid_tokens * 16, 256), dtype=torch.float32),
                    name="daam_tokens",
                    cmap="viridis",
                    rate=0,
                )
        self._offered = True
        return True

    def _installed_program_states(self) -> list[str]:
        if self._caliper is None:
            return []
        programs = getattr(self._caliper, "_programs", None)
        status_fn = getattr(programs, "status", None)
        if not callable(status_fn):
            return []
        try:
            items = status_fn()
        except Exception:
            return []
        return [str(item.get("state") or "") for item in items if isinstance(item, dict)]

    def _warmup_programs(self) -> None:
        if self._caliper is None:
            return
        programs = getattr(self._caliper, "_programs", None)
        if programs is None or not getattr(programs, "ACTIVE", False):
            return
        warmup = int(getattr(programs, "WARMUP_STEPS", 0))
        if warmup <= 0 and any(state == "waiting" for state in self._installed_program_states()):
            warmup = 1
        for _ in range(max(0, warmup)):
            self._caliper.step(0)

    def __enter__(self) -> "LiveDiffusionStream":
        import caliper
        import torch

        self._caliper = caliper
        self._torch = torch
        self._closed = False
        self._stop_requested = False
        self._offered = False
        self._holder = None
        self._watch = None
        self._last_snapshot_state = None

        if self.include_slabs:
            caliper.items("slabs", details={"label": [slab["name"] for slab in SLABS]})
        if self.word_labels:
            caliper.items("words", details={"label": list(self.word_labels)})

        existing = getattr(caliper, "_server", None)
        already_running = existing is not None and not existing.closed
        self.server = caliper.serve(control=True)
        if already_running:
            print(self.server.url, flush=True)

        if self.include_slabs or self.include_daam:
            device, holder_scope = _holder_device_and_scope(caliper, torch)
            include_slabs = self.include_slabs
            include_daam = self.include_daam
            num_words = max(1, len(self.word_labels))

            class _StreamTensorHolder(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    if include_slabs:
                        self.register_buffer(
                            "slabs_packed",
                            torch.zeros(SLABS_PACKED_SHAPE, dtype=torch.float32, device=device),
                        )
                        self.register_buffer(
                            "slab_stats",
                            torch.zeros((len(SLABS), 6), dtype=torch.float32, device=device),
                        )
                    if include_daam:
                        self.register_buffer(
                            "daam_words",
                            torch.zeros((num_words * 64, 64), dtype=torch.float32, device=device),
                        )
                        self.register_buffer(
                            "daam_ranges",
                            torch.zeros((num_words, 3), dtype=torch.float32, device=device),
                        )
                        x0_rgba = torch.zeros((512, 512, 4), dtype=torch.uint8, device=device)
                        x0_rgba[..., 3].fill_(255)
                        self.register_buffer("x0_full", x0_rgba)

            with holder_scope:
                self._holder = _StreamTensorHolder()
            self._watch = caliper.watch(
                self._holder,
                optimizer=None,
                activations=False,
                gradients=False,
                groups=False,
                scene=False,
            )

        self._stop_action = caliper.action(
            "caliper.stop",
            self._handle_stop,
            help="Ends the diffusion stream cleanly at the current evaluation.",
        )

        if self.link_file:
            _write_link_file(self.link_file, self.server.url)

        self.pre_offer()
        if self.wait_viewer > 0.0:
            deadline = time.monotonic() + self.wait_viewer
            while time.monotonic() < deadline:
                if self._viewer_attached():
                    if not self._offered:
                        self.pre_offer()
                        caliper.flush(timeout=0.5)
                    # Let an attaching viewer receive VIEWS, subscribe, and install any piece programs.
                    grace_end = min(deadline, time.monotonic() + 3.0)
                    last_count = self._subscription_count()
                    last_progs = tuple(self._installed_program_states())
                    stable_since = time.monotonic() if (last_count > 0 or last_progs) else None
                    warmed_waiting = False
                    while time.monotonic() < grace_end:
                        count = self._subscription_count()
                        progs = tuple(self._installed_program_states())
                        if count != last_count or progs != last_progs:
                            last_count = count
                            last_progs = progs
                            stable_since = time.monotonic() if (count > 0 or progs) else None
                        elif stable_since is not None and time.monotonic() - stable_since >= 0.08:
                            if any(s == "waiting" for s in progs) and not warmed_waiting:
                                warmed_waiting = True
                                self._warmup_programs()
                                progs = tuple(self._installed_program_states())
                                last_progs = progs
                            if not any(s == "waiting" for s in progs):
                                break
                        time.sleep(0.01)
                    if not warmed_waiting and self._installed_program_states():
                        self._warmup_programs()
                    break
                time.sleep(0.02)
        return self

    def publish_evaluation(
        self,
        evaluation: int,
        *,
        inference_step: int,
        timestep: float | int,
        startup_correction: bool,
        x0_128: np.ndarray,
        x0_512: np.ndarray,
        slab_maps: Mapping[str, np.ndarray] | None = None,
        slab_channel_stats: Mapping[str, Mapping[str, np.ndarray]] | None = None,
        attention: Mapping[str, np.ndarray] | None = None,
        daam_words_3d: np.ndarray | None = None,
        daam_tokens_3d: np.ndarray | None = None,
        daam_word_indices: Sequence[int] | None = None,
    ) -> None:
        """Publish all configured tensors for evaluation e and flush immediately."""
        if self.server is None or self._closed:
            raise RuntimeError("Use LiveDiffusionStream as an active context manager")
        caliper = self._caliper
        torch = self._torch
        step_index = int(evaluation)
        self.last_evaluation = step_index

        packed_slabs: np.ndarray | None = None
        slab_arrays: list[tuple[str, np.ndarray, float, float]] = []
        stats_rows: np.ndarray | None = None
        if slab_maps is not None:
            packed_slabs = _writable_array(pack_slabs(slab_maps), np.float32)
            stats_rows = np.zeros((len(SLABS), 6), dtype=np.float32)
            for index, spec in enumerate(SLABS):
                name = spec["name"]
                slab_2d = _writable_array(slab_maps[name], np.float32)
                p1, p99 = (float(value) for value in np.percentile(slab_2d, [1.0, 99.0]))
                if p99 <= p1:
                    p99 = p1 + 1e-6
                slab_arrays.append((name, slab_2d, p1, p99))
                slab_min = float(np.min(slab_2d))
                slab_max = float(np.max(slab_2d))
                slab_mean = float(np.mean(slab_2d))
                stats_rows[index] = (p1, p99, slab_min, slab_max, slab_mean, float(spec["res"]))
        x0_small = _writable_array(x0_128, np.uint8)
        x0_big = _writable_array(x0_512, np.uint8)
        if x0_small.shape != (128, 128, 3):
            raise ValueError(f"x0 must have shape (128, 128, 3), got {x0_small.shape}")
        if x0_big.shape != (512, 512, 3):
            raise ValueError(f"x0_full must have shape (512, 512, 3), got {x0_big.shape}")

        words_2d: np.ndarray | None = None
        ranges: np.ndarray | None = None
        if daam_words_3d is not None:
            words_3d = _writable_array(daam_words_3d, np.float32)
            if words_3d.ndim != 3 or words_3d.shape[1:] != (64, 64):
                raise ValueError(f"daam_words_3d must have shape (W, 64, 64), got {words_3d.shape}")
            num_words = words_3d.shape[0]
            words_2d = _writable_array(words_3d.reshape(num_words * 64, 64), np.float32)
            if daam_word_indices is not None:
                indices = [int(i) for i in daam_word_indices]
            elif len(self.word_indices) == num_words:
                indices = list(self.word_indices)
            else:
                indices = list(range(num_words))
            ranges = np.zeros((num_words, 3), dtype=np.float32)
            for idx in range(num_words):
                ranges[idx] = (float(indices[idx]), float(words_3d[idx].min()), float(words_3d[idx].max()))

        if self._holder is not None:
            with torch.no_grad():
                if (
                    packed_slabs is not None
                    and stats_rows is not None
                    and hasattr(self._holder, "slabs_packed")
                    and hasattr(self._holder, "slab_stats")
                ):
                    self._holder.slabs_packed.copy_(torch.from_numpy(packed_slabs))
                    self._holder.slab_stats.copy_(torch.from_numpy(stats_rows))
                if hasattr(self._holder, "x0_full"):
                    x0_rgba = np.empty((512, 512, 4), dtype=np.uint8)
                    x0_rgba[..., :3] = x0_big
                    x0_rgba[..., 3] = 255
                    self._holder.x0_full.copy_(torch.from_numpy(x0_rgba))
                if (
                    words_2d is not None
                    and ranges is not None
                    and hasattr(self._holder, "daam_words")
                    and hasattr(self._holder, "daam_ranges")
                    and tuple(self._holder.daam_words.shape) == words_2d.shape
                    and tuple(self._holder.daam_ranges.shape) == ranges.shape
                ):
                    self._holder.daam_words.copy_(torch.from_numpy(words_2d))
                    self._holder.daam_ranges.copy_(torch.from_numpy(ranges))

        caliper.step(step_index)
        if self._stop_requested:
            self.close()
            raise SystemExit(0)

        with self._immediate():
            if slab_maps is not None and packed_slabs is not None and stats_rows is not None:
                for name, slab_2d, p1, p99 in slab_arrays:
                    caliper.show(
                        torch.from_numpy(slab_2d),
                        name=name,
                        cmap="viridis",
                        vmin=p1,
                        vmax=p99,
                        rate=0,
                    )
                caliper.show(torch.from_numpy(packed_slabs), name="slabs_packed", rate=0)
                caliper.show(torch.from_numpy(stats_rows), name="slab_stats", rate=0, items="slabs")

            if attention is not None:
                mapped = map_attention_views(attention)
                sliced_list: list[np.ndarray] = []
                for view_name, raw_values in mapped:
                    sliced = np.asarray(raw_values, dtype=np.float32)[: self.valid_tokens]
                    if sliced.shape != (self.valid_tokens, 16, 16):
                        raise ValueError(
                            f"{view_name}: expected ({self.valid_tokens}, 16, 16), got {sliced.shape}"
                        )
                    sliced_list.append(sliced)
                    packed = _writable_array(sliced.reshape(self.valid_tokens * 16, 16), np.float32)
                    caliper.show(torch.from_numpy(packed), name=view_name, cmap="viridis", rate=0)
                if sliced_list:
                    mean_3d = np.mean(np.stack(sliced_list, axis=0), axis=0, dtype=np.float32)
                    mean_2d = _writable_array(mean_3d.reshape(self.valid_tokens * 16, 16), np.float32)
                    caliper.show(torch.from_numpy(mean_2d), name="attn/mean", cmap="viridis", rate=0)

            caliper.show(torch.from_numpy(x0_small), name="x0", rate=0)
            caliper.show(torch.from_numpy(x0_big), name="x0_full", rate=0)

            meta = np.array(
                [[float(step_index), float(inference_step), float(timestep), float(bool(startup_correction))]],
                dtype=np.float32,
            )
            caliper.show(torch.from_numpy(meta), name="eval_meta", rate=0)
            caliper.series(float(timestep), name="timestep")

            if words_2d is not None and ranges is not None:
                caliper.show(torch.from_numpy(words_2d), name="daam_words", cmap="viridis", rate=0)
                caliper.show(
                    torch.from_numpy(ranges),
                    name="daam_ranges",
                    rate=0,
                    items="words" if self.word_labels else None,
                )

            tokens_2d: np.ndarray | None = None
            if daam_tokens_3d is not None:
                tokens_3d = _writable_array(daam_tokens_3d, np.float32)
                if tokens_3d.ndim != 3 or tokens_3d.shape[1:] != (64, 64):
                    raise ValueError(f"daam_tokens_3d must have shape (T, 64, 64), got {tokens_3d.shape}")
                num_tokens = tokens_3d.shape[0]
                tokens_2d = _writable_array(tokens_3d.reshape(num_tokens * 16, 256), np.float32)
                caliper.show(torch.from_numpy(tokens_2d), name="daam_tokens", cmap="viridis", rate=0)

        self._last_snapshot_state = {
            "slab_arrays": slab_arrays,
            "packed_slabs": packed_slabs,
            "stats_rows": stats_rows,
            "x0_small": x0_small,
            "x0_big": x0_big,
            "meta": meta,
            "words_2d": words_2d,
            "ranges": ranges,
            "tokens_2d": tokens_2d,
        }
        # A capture retains each evaluation, including the first, without training cadence gaps.
        caliper._programs.at_step(step_index, capture=True)
        caliper.flush(timeout=1.0)

    def _republish_last_snapshots(self) -> None:
        """Re-publish the final evaluation's snapshot views for newly attached blueprints during hold."""
        if self._closed or self.server is None or self._last_snapshot_state is None:
            return
        caliper = self._caliper
        torch = self._torch
        state = self._last_snapshot_state
        slab_arrays = state["slab_arrays"]
        packed_slabs = state["packed_slabs"]
        stats_rows = state["stats_rows"]
        x0_small = state["x0_small"]
        x0_big = state["x0_big"]
        meta = state["meta"]
        words_2d = state["words_2d"]
        ranges = state["ranges"]
        tokens_2d = state["tokens_2d"]

        with torch.inference_mode(), self._immediate():
            if packed_slabs is not None and stats_rows is not None:
                for name, slab_2d, p1, p99 in slab_arrays:  # type: ignore[union-attr]
                    caliper.show(
                        torch.from_numpy(slab_2d),
                        name=name,
                        cmap="viridis",
                        vmin=p1,
                        vmax=p99,
                        rate=0,
                    )
                caliper.show(torch.from_numpy(packed_slabs), name="slabs_packed", rate=0)
                caliper.show(torch.from_numpy(stats_rows), name="slab_stats", rate=0, items="slabs")
            caliper.show(torch.from_numpy(x0_small), name="x0", rate=0)
            caliper.show(torch.from_numpy(x0_big), name="x0_full", rate=0)
            caliper.show(torch.from_numpy(meta), name="eval_meta", rate=0)
            if words_2d is not None and ranges is not None:
                caliper.show(torch.from_numpy(words_2d), name="daam_words", cmap="viridis", rate=0)
                caliper.show(
                    torch.from_numpy(ranges),
                    name="daam_ranges",
                    rate=0,
                    items="words" if self.word_labels else None,
                )
            if tokens_2d is not None:
                caliper.show(torch.from_numpy(tokens_2d), name="daam_tokens", cmap="viridis", rate=0)
        caliper.flush(timeout=1.0)

    def _pending_hold_programs(self, status_fn) -> bool:
        try:
            items = status_fn()
        except Exception:
            return False
        return any(
            isinstance(item, dict)
            and str(item.get("state") or "") in ("waiting", "compiled", "running")
            and (int(item.get("runs") or 0) == 0 or item.get("last_step") != self.last_evaluation)
            for item in items
        )

    def _service_hold_programs(self) -> bool:
        """Ensure any installed GPU piece runs at ``last_evaluation`` while holding the stream open."""
        if self._closed or self._caliper is None or self.last_evaluation <= 0:
            return False
        programs = getattr(self._caliper, "_programs", None)
        if programs is None or not getattr(programs, "ACTIVE", False):
            return False
        status_fn = getattr(programs, "status", None)
        at_step_fn = getattr(programs, "at_step", None)
        if not callable(status_fn) or not callable(at_step_fn):
            return False
        if not self._pending_hold_programs(status_fn):
            return False
        self._republish_last_snapshots()
        with self._torch.inference_mode():
            at_step_fn(int(self.last_evaluation), capture=True)
        self._caliper.flush(timeout=1.0)
        return True

    def _hold_after_finish(self) -> None:
        if self.hold_seconds <= 0.0 or self._closed:
            return
        caliper = self._caliper
        caliper.flush(timeout=2.0)
        deadline = time.monotonic() + self.hold_seconds
        ctl = getattr(caliper, "_CTL", None)
        last_sub_count = self._subscription_count()
        last_service_at = 0.0
        while time.monotonic() < deadline and not self._stop_requested:
            if ctl is not None and getattr(ctl, "queue", None):
                caliper.step(self.last_evaluation)
                if self._stop_requested:
                    break
            now = time.monotonic()
            if now - last_service_at >= 0.2:
                if self._service_hold_programs():
                    last_service_at = time.monotonic()
                    last_sub_count = self._subscription_count()
            sub_count = self._subscription_count()
            if sub_count != last_sub_count:
                last_sub_count = sub_count
                self._republish_last_snapshots()
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            time.sleep(min(0.05, remaining))

    def close(self) -> None:
        """Flush pending snapshots and close Caliper and the live server."""
        if self._closed:
            return
        self._closed = True
        caliper = self._caliper
        server, self.server = self.server, None
        action, self._stop_action = self._stop_action, None
        watch, self._watch = self._watch, None
        self._holder = None
        self._last_snapshot_state = None
        if caliper is not None:
            try:
                caliper.flush(timeout=2.0)
            except Exception:
                pass
        if action is not None:
            try:
                action.remove()
            except Exception:
                pass
        if watch is not None:
            try:
                watch.remove()
            except Exception:
                pass
        try:
            if caliper is not None:
                caliper.close()
        finally:
            if server is not None and not server.closed:
                try:
                    server.close()
                except Exception:
                    pass

    def __exit__(self, exc_type, exc, traceback) -> bool:
        if exc_type is None and not self._stop_requested and self.hold_seconds > 0.0:
            self._hold_after_finish()
        self.close()
        return False
