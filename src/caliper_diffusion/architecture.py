"""Stable Diffusion 1.5 slabs and skip slots from the landing page."""

from collections.abc import Mapping

import numpy as np

SLABS = (
    dict(id="latent", name="latent", res=64, ch=4, arm="L", d=0, attn=0, slots=0, plane=True),
    dict(id="conv_in", name="conv_in", res=64, ch=320, arm="L", d=1, attn=0, slots=1),
    dict(id="down0", name="down0", res=64, ch=320, arm="L", d=2, attn=2, slots=2),
    dict(id="ds0", name="down0.downsample", res=32, ch=320, arm="L", d=3, attn=0, slots=1),
    dict(id="down1", name="down1", res=32, ch=640, arm="L", d=4, attn=2, slots=2),
    dict(id="ds1", name="down1.downsample", res=16, ch=640, arm="L", d=5, attn=0, slots=1),
    dict(id="down2", name="down2", res=16, ch=1280, arm="L", d=6, attn=2, slots=2),
    dict(id="ds2", name="down2.downsample", res=8, ch=1280, arm="L", d=7, attn=0, slots=1),
    dict(id="down3", name="down3", res=8, ch=1280, arm="L", d=8, attn=0, slots=2),
    dict(id="mid", name="mid", res=8, ch=1280, arm="M", d=9, attn=1, slots=0),
    dict(id="up0", name="up0", res=8, ch=1280, arm="R", d=8, attn=0, slots=3),
    dict(id="us0", name="up0.upsample", res=16, ch=1280, arm="R", d=7, attn=0, slots=0),
    dict(id="up1", name="up1", res=16, ch=1280, arm="R", d=6, attn=3, slots=3),
    dict(id="us1", name="up1.upsample", res=32, ch=1280, arm="R", d=5, attn=0, slots=0),
    dict(id="up2", name="up2", res=32, ch=640, arm="R", d=4, attn=3, slots=3),
    dict(id="us2", name="up2.upsample", res=64, ch=640, arm="R", d=3, attn=0, slots=0),
    dict(id="up3", name="up3", res=64, ch=320, arm="R", d=2, attn=3, slots=3),
    dict(id="out", name="conv_out", res=64, ch=4, arm="R", d=0, attn=0, slots=0, plane=True),
)

# Each tuple is (source slab ID, source slot, target slab ID, target ResNet index).
SKIPS = (
    ("conv_in", 0, "up3", 2),
    ("down0", 0, "up3", 1),
    ("down0", 1, "up3", 0),
    ("ds0", 0, "up2", 2),
    ("down1", 0, "up2", 1),
    ("down1", 1, "up2", 0),
    ("ds1", 0, "up1", 2),
    ("down2", 0, "up1", 1),
    ("down2", 1, "up1", 0),
    ("ds2", 0, "up0", 2),
    ("down3", 0, "up0", 1),
    ("down3", 1, "up0", 0),
)

SLAB_BY_NAME = {slab["name"]: slab for slab in SLABS}
SLAB_BY_ID = {slab["id"]: slab for slab in SLABS}

SLABS_PACKED_COLS = 64


def _build_slab_offsets() -> tuple[dict[str, int], tuple[int, ...], int]:
    offsets: dict[str, int] = {}
    offset_list: list[int] = []
    cursor = 0
    for slab in SLABS:
        offsets[slab["name"]] = cursor
        offset_list.append(cursor)
        cursor += int(slab["res"]) * int(slab["res"])
    return offsets, tuple(offset_list), cursor


SLAB_OFFSETS, SLAB_OFFSET_LIST, SLABS_PACKED_ELEMENTS = _build_slab_offsets()
if SLABS_PACKED_ELEMENTS % SLABS_PACKED_COLS != 0:
    raise ValueError("Packed slab element count must divide evenly by 64")
SLABS_PACKED_ROWS = SLABS_PACKED_ELEMENTS // SLABS_PACKED_COLS
SLABS_PACKED_SHAPE = (SLABS_PACKED_ROWS, SLABS_PACKED_COLS)


def pack_slabs(slab_maps: Mapping[str, np.ndarray]) -> np.ndarray:
    """Concatenate all 18 spatial slab maps in SLABS order into a (468, 64) float32 array."""
    flat = np.empty((SLABS_PACKED_ELEMENTS,), dtype=np.float32)
    for slab in SLABS:
        name = slab["name"]
        res = int(slab["res"])
        arr = np.asarray(slab_maps[name], dtype=np.float32)
        if arr.shape != (res, res):
            raise ValueError(f"{name}: expected ({res}, {res}), got {arr.shape}")
        start = SLAB_OFFSETS[name]
        flat[start : start + res * res] = arr.reshape(-1)
    return np.ascontiguousarray(flat.reshape(SLABS_PACKED_SHAPE), dtype=np.float32)
