import json

import numpy as np
import pytest
from PIL import Image

from caliper_diffusion.architecture import SKIPS, SLABS
from caliper_diffusion.export import export_bundle, pack_atlas, proof_frames, quantize


def test_architecture_matches_landing_slabs_and_skip_slots():
    assert [slab["name"] for slab in SLABS] == [
        "latent", "conv_in", "down0", "down0.downsample", "down1",
        "down1.downsample", "down2", "down2.downsample", "down3", "mid",
        "up0", "up0.upsample", "up1", "up1.upsample", "up2",
        "up2.upsample", "up3", "conv_out",
    ]
    assert sum(slab["attn"] for slab in SLABS) == 16
    assert len(SKIPS) == 12
    by_id = {slab["id"]: slab for slab in SLABS}
    assert len({(source, slot) for source, slot, _, _ in SKIPS}) == 12
    assert len({(target, slot) for _, _, target, slot in SKIPS}) == 12
    for source, source_slot, target, target_slot in SKIPS:
        assert source_slot < by_id[source]["slots"]
        assert target_slot < by_id[target]["slots"]
        assert by_id[source]["res"] == by_id[target]["res"]


def test_quantization_roundtrip_uses_full_sequence_range():
    values = np.array([[[-4, 2], [7, 1]], [[6, 11], [-2, 3]]], np.float32)
    pixels, limits = quantize(values)
    assert limits == [-4, 11]
    reconstructed = limits[0] + pixels.astype(float) / 255 * (limits[1] - limits[0])
    assert np.max(np.abs(reconstructed - values)) <= 15 / 510 + 1e-6
    constant, limits = quantize(np.full((2, 2), 3.5))
    assert limits == [3.5, 3.5]
    assert not constant.any()
    with pytest.raises(ValueError, match="finite"):
        quantize(np.array([np.nan]))


def test_percentile_quantization_saturates_outliers():
    values = np.concatenate([np.linspace(0, 1, 998), [50, -50]]).astype(np.float32)
    pixels, (low, high) = quantize(values, (1, 99))
    assert -50 < low < 0.05 and 0.95 < high < 50
    assert pixels[-2] == 255 and pixels[-1] == 0
    assert np.ptp(pixels[:998]) == 255


def test_atlas_roundtrip_preserves_tile_order_and_orientation():
    frames = np.arange(6 * 2 * 3, dtype=np.uint8).reshape(6, 2, 3)
    atlas, layout = pack_atlas(frames)
    pixels = np.asarray(atlas)
    assert atlas.mode == "L"
    for index, expected in enumerate(frames):
        x = (index % layout["columns"]) * 3
        y = (index // layout["columns"]) * 2
        np.testing.assert_array_equal(pixels[y:y + 2, x:x + 3], expected)
    assert max(atlas.size) <= 4096


def _fixture(count=2):
    rng = np.random.default_rng(7)
    maps = {
        slab["name"]: rng.uniform(0, 3, (count, slab["res"], slab["res"])).astype(np.float32)
        for slab in SLABS
    }
    stats = {
        slab["name"]: {
            name: rng.uniform(0, 1, (count, slab["ch"])).astype(np.float32)
            for name in ("mean", "std", "max")
        }
        for slab in SLABS
    }
    x0 = rng.integers(0, 256, (count, 128, 128, 3), dtype=np.uint8)
    attention = {"down_blocks.2.attentions.0": rng.uniform(0, 1, (count, 3, 16, 16)).astype(np.float32)}
    metadata = {"tokens": [{"text": "a"}, {"text": "coral"}, {"text": "reef"}], "steps": list(range(count))}
    return maps, stats, x0, attention, metadata


def test_export_bundle_roundtrip_and_budget(tmp_path):
    maps, stats, x0, attention, metadata = _fixture()
    bundle = tmp_path / "export"
    result = export_bundle(maps, stats, x0, attention, metadata, bundle, tmp_path / "proof.png")
    scene = json.loads((bundle / "scene.json").read_text())
    assert len(scene["slabs"]) == 18
    assert scene["frame_count"] == 2
    assert scene["slabs"][-1]["name"] == "conv_out"
    assert scene["slabs"][-1]["id"] == "out"
    assert result["total_bytes"] < 15_000_000
    assert result["total_bytes"] == sum(path.stat().st_size for path in bundle.iterdir())
    assert (tmp_path / "proof.png").is_file()
    for slab in scene["slabs"]:
        atlas = slab["atlas"]
        with Image.open(bundle / atlas["file"]) as image:
            assert image.mode == "L"
            assert max(image.size) <= 4096
            pixels = np.asarray(image)
        low, high = slab["value_range"]
        restored = low + pixels[:slab["res"], :slab["res"]].astype(float) / 255 * (high - low)
        expected = np.clip(maps[slab["name"]][0], low, high)
        assert np.max(np.abs(restored - expected)) <= (high - low) / 510 + 1e-6
        assert slab["data_range"][0] <= low <= high <= slab["data_range"][1]
    with np.load(bundle / "channel-stats.npz", allow_pickle=False) as saved:
        assert len(saved.files) == 54
        np.testing.assert_array_equal(saved["down2/mean"], stats["down2"]["mean"])
    atlas = scene["attention"][0]["atlas"]
    assert atlas["count"] == 6
    assert scene["attention"][0]["token_count"] == 3
    with Image.open(bundle / "x0.png") as image:
        assert image.mode == "RGB"
        np.testing.assert_array_equal(np.asarray(image)[:128, :128], x0[0])
    with pytest.raises(ValueError, match="empty"):
        export_bundle(maps, stats, x0, attention, metadata, bundle, tmp_path / "proof.png")


def test_export_rejects_missing_capture_before_writes(tmp_path):
    maps, stats, x0, attention, metadata = _fixture()
    maps.pop("mid")
    with pytest.raises(ValueError, match="Missing slab: mid"):
        export_bundle(maps, stats, x0, attention, metadata, tmp_path / "export", tmp_path / "proof.png")
    assert not (tmp_path / "export").exists()


def test_pndm_bundle_budget_and_proof_steps(tmp_path):
    from diffusers import PNDMScheduler

    from caliper_diffusion.capture import step_records

    scheduler = PNDMScheduler(skip_prk_steps=True, steps_offset=1)
    scheduler.set_timesteps(50)
    assert len(scheduler.timesteps) == 51
    assert scheduler.timesteps[:3].tolist() == [981, 961, 961]
    records = step_records(scheduler.timesteps)
    maps, stats, x0, _, metadata = _fixture(51)
    rng = np.random.default_rng(11)
    metadata["tokens"] = [f"token {index}" for index in range(13)]
    metadata["steps"] = records
    metadata["requested_steps"] = 50
    selected = proof_frames(metadata, 51)
    assert [record["inference_step"] for record in selected] == [1, 10, 25, 50]
    assert [record["evaluation"] for record in selected] == [2, 11, 26, 51]
    assert [record["frame_index"] for record in selected] == [1, 10, 25, 50]
    assert selected[0]["startup_correction"] is True
    for index in range(51):
        x0[index, 56:72, 56:72] = [index, 255 - index, index * 4]
    attention = {
        f"cross_attention_{index}": rng.random((51, 13, 16, 16), dtype=np.float32)
        for index in range(5)
    }
    result = export_bundle(maps, stats, x0, attention, metadata, tmp_path / "export", tmp_path / "proof.png")
    assert result["total_bytes"] < 15_000_000
    for path in (tmp_path / "export").glob("*.png"):
        with Image.open(path) as image:
            assert max(image.size) <= 4096
    scene = json.loads((tmp_path / "export" / "scene.json").read_text())
    assert scene["proof_frames"] == selected
    with Image.open(tmp_path / "proof.png") as proof:
        for column, frame_index in enumerate((1, 10, 25, 50)):
            # Sample the center of each x0 proof tile, below its inference-step label.
            assert proof.getpixel((156 + column * 192 + 88, 56 + 88)) == (frame_index, 255 - frame_index, frame_index * 4)
