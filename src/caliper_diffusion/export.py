"""Export scalar data as PNG atlases with explicit ranges and tile layouts."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .architecture import SKIPS, SLABS

MAX_ATLAS_SIDE = 4096
BUNDLE_LIMIT = 15_000_000


SLAB_PERCENTILES = (1.0, 99.0)


def quantize(values: np.ndarray, percentiles: tuple[float, float] | None = None) -> tuple[np.ndarray, list[float]]:
    """Use one range for the full sequence and round to the nearest integer.

    With percentiles, the range runs between those percentiles of the full sequence and values
    outside it saturate. A few outlier cells then do not compress every other cell into the
    bottom of the scale.
    """
    values = np.asarray(values, dtype=np.float32)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Scalar data must contain finite values")
    if percentiles is None:
        low, high = float(values.min()), float(values.max())
    else:
        low, high = (float(v) for v in np.percentile(values, percentiles))
    if high == low:
        return np.zeros(values.shape, dtype=np.uint8), [low, high]
    normalized = (values.astype(np.float64) - low) * (255.0 / (high - low))
    return np.rint(normalized).clip(0, 255).astype(np.uint8), [low, high]


def pack_atlas(frames: np.ndarray) -> tuple[Image.Image, dict[str, Any]]:
    """Place tiles from left to right, then from top to bottom."""
    frames = np.asarray(frames)
    if frames.dtype != np.uint8 or frames.ndim not in (3, 4):
        raise ValueError("Atlas frames must be uint8 with shape (N,H,W) or (N,H,W,3)")
    count, height, width = frames.shape[:3]
    if not count or min(width, height) < 1 or max(width, height) > MAX_ATLAS_SIDE:
        raise ValueError("Invalid atlas tile size or count")
    if frames.ndim == 4 and frames.shape[-1] != 3:
        raise ValueError("Color atlas frames must use three RGB channels")
    max_columns, max_rows = MAX_ATLAS_SIDE // width, MAX_ATLAS_SIDE // height
    if count > max_columns * max_rows:
        raise ValueError("Atlas exceeds the 4096 pixel limit")
    columns = min(max_columns, max(1, math.ceil(math.sqrt(count * height / width))))
    columns = max(columns, math.ceil(count / max_rows))
    rows = math.ceil(count / columns)
    shape = (rows * height, columns * width) + (() if frames.ndim == 3 else (3,))
    pixels = np.zeros(shape, dtype=np.uint8)
    for index, frame in enumerate(frames):
        x, y = (index % columns) * width, (index // columns) * height
        pixels[y : y + height, x : x + width] = frame
    image = Image.fromarray(pixels)
    layout = {
        "width": image.width,
        "height": image.height,
        "tile_width": width,
        "tile_height": height,
        "columns": columns,
        "rows": rows,
        "count": count,
        "order": "row-major",
        "origin": "top-left",
        "padding": 0,
        "filter": "nearest",
        "color_space": "linear" if frames.ndim == 3 else "sRGB",
        "png_mode": image.mode,
    }
    return image, layout


def _slab_value(values: Mapping[str, Any], slab: dict[str, Any]) -> Any:
    if slab["name"] in values:
        return values[slab["name"]]
    if slab["id"] in values:
        return values[slab["id"]]
    raise ValueError(f"Missing slab: {slab['name']}")


def _save_atlas(frames: np.ndarray, path: Path) -> dict[str, Any]:
    image, layout = pack_atlas(frames)
    image.save(path, optimize=True)
    return {"file": path.name, **layout}


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported metadata type: {type(value).__name__}")


def proof_frames(metadata: Mapping[str, Any], count: int) -> list[dict[str, Any]]:
    """Select the last evaluation of inference steps 1, 10, 25, and 50."""
    records = metadata.get("steps", [])
    if records and all(isinstance(record, Mapping) and "inference_step" in record for record in records):
        # The PNDM startup correction is the second evaluation of inference step 1.
        by_step = {
            int(record["inference_step"]): {"frame_index": index, **record}
            for index, record in enumerate(records)
        }
        return [by_step[step] for step in (1, 10, 25, 50) if step in by_step]
    return [
        {"frame_index": index, "inference_step": index + 1, "evaluation": index + 1}
        for index in (0, 9, 24, 49) if index < count
    ]


def write_proof(
    maps: Mapping[str, np.ndarray], x0: np.ndarray, path: Path,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Show full-sequence scalar ranges beside the decoded clean predictions."""
    from matplotlib import colormaps

    count = len(x0)
    selected = proof_frames(metadata or {}, count)
    if not selected:
        raise ValueError("Proof sheet requires at least one frame")
    names = ("latent", "conv_in", "down2", "mid", "up3", "conv_out")
    cell, gap, left, top = 176, 16, 156, 56
    width = left + len(selected) * (cell + gap)
    height = top + (len(names) + 1) * (cell + gap) + 24
    sheet = Image.new("RGB", (width, height), "#181b20")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=15)
    small = ImageFont.load_default(size=11)
    for column, record in enumerate(selected):
        x = left + column * (cell + gap)
        draw.text((x, 15), f"Step {record['inference_step']}", font=font, fill="white")
        label = f"Evaluation {record['evaluation']}"
        if "timestep" in record:
            label += f" · t = {record['timestep']}"
        draw.text((x, 36), label, font=small, fill="#bac3cf")
    draw.text((16, top + cell // 2), "Predicted x0", font=font, fill="white")
    for column, record in enumerate(selected):
        index = record["frame_index"]
        frame = Image.fromarray(x0[index]).resize((cell, cell), Image.Resampling.LANCZOS)
        sheet.paste(frame, (left + column * (cell + gap), top))
    for row, name in enumerate(names, start=1):
        slab = next(slab for slab in SLABS if slab["name"] == name)
        values = np.asarray(_slab_value(maps, slab), dtype=np.float32)
        codes, limits = quantize(values)
        y = top + row * (cell + gap)
        draw.text((16, y + 55), name, font=font, fill="white")
        draw.text((16, y + 79), f"{slab['res']} x {slab['res']}", font=small, fill="#bac3cf")
        draw.text((16, y + 99), f"{limits[0]:.3g} to {limits[1]:.3g}", font=small, fill="#bac3cf")
        for column, record in enumerate(selected):
            index = record["frame_index"]
            rgba = colormaps["viridis"](codes[index].astype(np.float32) / 255.0, bytes=True)
            frame = Image.fromarray(rgba[:, :, :3]).resize((cell, cell), Image.Resampling.NEAREST)
            sheet.paste(frame, (left + column * (cell + gap), y))
    draw.text((16, height - 19), "L2 across channels. Each slab uses one range across all steps.", font=small, fill="#bac3cf")
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, optimize=True)


def export_bundle(
    maps: Mapping[str, np.ndarray],
    channel_stats: Mapping[str, Mapping[str, np.ndarray]],
    x0: np.ndarray,
    attention: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
    output: Path,
    proof_path: Path,
) -> dict[str, Any]:
    """Write the website bundle and proof sheet; return paths and file sizes."""
    output, proof_path = Path(output), Path(proof_path)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Export directory must be empty")
    x0 = np.asarray(x0)
    if x0.dtype != np.uint8 or x0.ndim != 4 or x0.shape[-1] != 3 or len(x0) < 1:
        raise ValueError("x0 must contain uint8 RGB frames")
    count = len(x0)
    if "steps" in metadata and len(metadata["steps"]) != count:
        raise ValueError("Step metadata count does not match x0")
    prepared: list[tuple[dict[str, Any], np.ndarray, list[float], list[float], list[float]]] = []
    statistics: dict[str, np.ndarray] = {}
    for slab in SLABS:
        values = np.asarray(_slab_value(maps, slab), dtype=np.float32)
        if values.shape != (count, slab["res"], slab["res"]):
            raise ValueError(f"Wrong activation shape for {slab['name']}: {values.shape}")
        codes, limits = quantize(values, SLAB_PERCENTILES)
        clipped = [float((values < limits[0]).mean()), float((values > limits[1]).mean())]
        prepared.append((slab, codes, limits, [float(values.min()), float(values.max())], clipped))
        stats = _slab_value(channel_stats, slab)
        for statistic in ("mean", "std", "max"):
            array = np.asarray(stats[statistic], dtype=np.float32)
            if array.shape != (count, slab["ch"]) or not np.isfinite(array).all():
                raise ValueError(f"Wrong channel statistics for {slab['name']}/{statistic}")
            statistics[f"{slab['name']}/{statistic}"] = array
    prepared_attention = []
    for module, values in attention.items():
        values = np.asarray(values, dtype=np.float32)
        if values.ndim != 4 or values.shape[0] != count or values.shape[2:] != (16, 16) or values.shape[1] < 1:
            raise ValueError(f"Wrong cross-attention shape for {module}: {values.shape}")
        if "tokens" in metadata and len(metadata["tokens"]) != values.shape[1]:
            raise ValueError("Token metadata count does not match cross-attention maps")
        codes, limits = quantize(values)
        prepared_attention.append((module, codes, limits))
    output.mkdir(parents=True, exist_ok=True)
    slabs = []
    for slab, codes, limits, data_range, clipped in prepared:
        atlas = _save_atlas(codes, output / f"slab-{slab['id']}.png")
        slabs.append({
            **slab,
            "resolution": slab["res"],
            "channels": slab["ch"],
            "has_cross_attention": bool(slab["attn"]),
            "value_range": limits,
            "value_range_percentiles": list(SLAB_PERCENTILES),
            "data_range": data_range,
            "clipped_fraction": clipped,
            "quantization": "round(255 * (value - min) / (max - min)), clipped to 0..255, with value_range as "
                            "min and max; constant range maps to 0",
            "atlas": atlas,
        })
    attention_exports = []
    for module, codes, limits in prepared_attention:
        digest = hashlib.sha256(module.encode()).hexdigest()[:12]
        flat = codes.reshape((-1, 16, 16))
        atlas = _save_atlas(flat, output / f"attention-{digest}.png")
        attention_exports.append({
            "module": module,
            "resolution": 16,
            "token_count": codes.shape[1],
            "value_range": limits,
            "reduction": "conditional branch; mean across attention heads",
            "tile_index": "evaluation_index * token_count + token_index",
            "atlas": atlas,
        })
    np.savez_compressed(output / "channel-stats.npz", **statistics)
    scene = {
        "schema_version": 1,
        "metadata": dict(metadata),
        "frame_count": count,
        "evaluation_index_base": 0,
        "frame_order": "U-Net evaluation order; metadata.steps identifies inference steps and startup corrections",
        "slabs": slabs,
        "skips": [list(skip) for skip in SKIPS],
        "skip_fields": ["source_id", "source_slot", "target_id", "target_resnet_index"],
        "cross_attention_transformer_count": sum(slab["attn"] for slab in SLABS),
        "attention": attention_exports,
        "x0": {"atlas": _save_atlas(x0, output / "x0.png"), "tile_index": "evaluation_index"},
        "proof_frames": proof_frames(metadata, count),
        "channel_stats": {
            "file": "channel-stats.npz",
            "dtype": "float32",
            "shape": ["evaluation", "channel"],
            "keys": "<slab name>/<mean|std|max>",
            "mean_axes": ["height", "width"],
            "std_correction": 0,
            "max": "signed maximum over spatial positions",
        },
        "scalar_textures": {
            "format": "8-bit grayscale PNG",
            "decode": "min + (pixel / 255) * (max - min)",
            "colormap": "viridis",
            "colormap_location": "page shader or canvas; scalar PNGs contain no colors",
            "range_scope": "one range per slab or attention module across all steps and tokens",
            "orientation": "tensor row 0 at PNG top; tensor column 0 at PNG left",
            "webgl": "Use a linear texture color space, nearest filters, and no mipmaps; disable flipY or convert top-left UVs.",
        },
    }
    scene_path = output / "scene.json"
    scene_path.write_text(json.dumps(scene, indent=2, default=_json_value, allow_nan=False) + "\n")
    write_proof(maps, x0, proof_path, metadata)
    files = {path.name: path.stat().st_size for path in sorted(output.iterdir()) if path.is_file()}
    total = sum(files.values())
    if total > BUNDLE_LIMIT:
        raise ValueError(f"Export is {total} bytes; budget is {BUNDLE_LIMIT} bytes")
    return {"scene": str(scene_path), "files": files, "total_bytes": total, "proof_bytes": proof_path.stat().st_size}
