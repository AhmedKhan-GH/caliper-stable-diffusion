"""Hooks for SD 1.5 slabs and Prompt-to-Prompt attention observations."""

from __future__ import annotations

from contextlib import AbstractContextManager
from types import MethodType

import numpy as np
import torch
from diffusers.models.attention_processor import AttnProcessor

from .architecture import SLABS


def reduce_activation(batch: torch.Tensor) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Reduce only the conditional half of a one-image CFG batch."""
    if batch.ndim != 4 or batch.shape[0] != 2:
        raise ValueError("Expected one unconditional and one conditional NCHW sample")
    value = batch.detach()[1].float()
    spatial = torch.linalg.vector_norm(value, dim=0).cpu().numpy()
    flat = value.flatten(1)
    stats = {
        "mean": flat.mean(1).cpu().numpy(),
        "std": flat.std(1, correction=0).cpu().numpy(),
        "max": flat.max(1).values.cpu().numpy(),
    }
    if not np.isfinite(spatial).all() or any(not np.isfinite(a).all() for a in stats.values()):
        raise ValueError("Nonfinite activation")
    return spatial, stats


def conditional_attention(probabilities: torch.Tensor, heads: int) -> np.ndarray:
    """Average conditional attention heads without normalization across pixels."""
    if probabilities.shape != (2 * heads, 256, 77):
        raise ValueError("Expected CFG attention with 256 spatial queries and 77 text tokens")
    result = probabilities.detach()[heads:].float().mean(0)
    return result.transpose(0, 1).reshape(77, 16, 16).cpu().numpy()


def predict_x0(sample: torch.Tensor, epsilon: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Compute the clean estimate from current guided epsilon, before the PNDM update."""
    alpha = alpha.to(device=sample.device, dtype=torch.float32)
    return (sample.float() - (1 - alpha).sqrt() * epsilon.float()) / alpha.sqrt()


class CaptureHooks(AbstractContextManager):
    """Observe all slabs and the five 16 by 16 cross-attention modules."""

    def __init__(self, unet):
        self.unet = unet
        self.maps = {s["name"]: [] for s in SLABS}
        self.channel_stats = {s["name"]: {k: [] for k in ("mean", "std", "max")} for s in SLABS}
        self.attention: dict[str, list[np.ndarray]] = {}
        self.handles = []
        self.original_attention = []
        self.seen: set[str] = set()
        self.attention_seen: set[str] = set()
        self.latent_view = torch.nn.Identity()

    def _slab(self, name):
        spec = next(s for s in SLABS if s["name"] == name)

        def hook(_module, _inputs, output):
            if name in self.seen:
                raise ValueError(f"Duplicate slab in one evaluation: {name}")
            value = output[0] if isinstance(output, tuple) else output
            if hasattr(value, "sample"):
                value = value.sample
            expected = (2, spec["ch"], spec["res"], spec["res"])
            if tuple(value.shape) != expected:
                raise ValueError(f"{name}: expected {expected}, got {tuple(value.shape)}")
            spatial, stats = reduce_activation(value)
            self.maps[name].append(spatial)
            for key, stat in stats.items():
                self.channel_stats[name][key].append(stat)
            self.seen.add(name)

        return hook

    def _start(self, _module, args, kwargs):
        self.seen.clear()
        self.attention_seen.clear()
        sample = args[0] if args else kwargs["sample"]
        self.latent_view(sample)

    def _end(self, _module, _inputs, _output):
        if self.seen != set(self.maps) or self.attention_seen != set(self.attention):
            raise ValueError("One or more slab or attention hooks did not fire")

    def __enter__(self):
        modules = {"latent": self.latent_view, "conv_in": self.unet.conv_in,
                   "mid": self.unet.mid_block, "conv_out": self.unet.conv_out}
        for side, blocks, sampler in (("down", self.unet.down_blocks, "downsamplers"),
                                      ("up", self.unet.up_blocks, "upsamplers")):
            for i, block in enumerate(blocks):
                # Block.forward includes sampling. The slab precedes that sampler.
                layers = block.attentions if getattr(block, "attentions", None) else block.resnets
                modules[f"{side}{i}"] = layers[-1]
                samplers = getattr(block, sampler, None)
                if samplers:
                    modules[f"{side}{i}.{'downsample' if side == 'down' else 'upsample'}"] = samplers[0]
        if set(modules) != set(self.maps):
            raise ValueError("U-Net architecture does not match the 18 site slabs")
        for name, module in modules.items():
            self.handles.append(module.register_forward_hook(self._slab(name)))
        self.handles.append(self.unet.register_forward_pre_hook(self._start, with_kwargs=True))
        self.handles.append(self.unet.register_forward_hook(self._end))

        count = 0
        for name, module in self.unet.named_modules():
            if not name.endswith("attn2"):
                continue
            count += 1
            if not name.startswith(("down_blocks.2.", "up_blocks.1.")):
                continue
            self.attention[name] = []
            original = module.get_attention_scores
            self.original_attention.append((module, module.processor, original))

            def scores(attn, query, key, attention_mask=None, *, path=name, delegate=original):
                probabilities = delegate(query, key, attention_mask)
                if path in self.attention_seen:
                    raise ValueError(f"Duplicate attention in one evaluation: {path}")
                values = conditional_attention(probabilities, attn.heads)
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite cross-attention")
                self.attention[path].append(values)
                self.attention_seen.add(path)
                return probabilities

            # Use Diffusers' own explicit processor. Observe its probabilities unchanged.
            module.set_processor(AttnProcessor())
            module.get_attention_scores = MethodType(scores, module)
        if count != 16 or len(self.attention) != 5:
            self.__exit__(None, None, None)
            raise ValueError("Expected 16 cross-attention transformers and five at 16 by 16")
        return self

    def arrays(self):
        return (
            {name: np.stack(values) for name, values in self.maps.items()},
            {name: {key: np.stack(values) for key, values in stats.items()}
             for name, stats in self.channel_stats.items()},
            {name: np.stack(values) for name, values in self.attention.items()},
        )

    def __exit__(self, *_exc):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        for module, processor, scores in self.original_attention:
            module.set_processor(processor)
            module.get_attention_scores = scores
        self.original_attention.clear()
        return False
