from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import warnings

import numpy as np
from PIL import Image
import pytest
import torch

from caliper_diffusion import finetune
from caliper_diffusion.finetune import (
    CAPTION,
    DEFAULT_STEPS,
    GUIDANCE,
    LEARNING_RATE,
    MAX_GRAD_NORM,
    NORM_EVERY,
    RANK,
    format_lora_norms,
    image_index,
    pixels_to_photo,
    resize_rgb_uint8,
    resolve_data_dir,
    step_generator,
    to_pixels,
)


@pytest.mark.parametrize(("cuda", "mps", "parent", "resume", "expected"), [
    (True, False, None, None, "cuda"),
    (False, True, None, None, "mps"),
    (False, False, None, None, "cpu"),
    (True, True, "parent", None, "mps"),
    (True, False, None, "checkpoint.pt", "cpu"),
])
def test_training_device_selection(monkeypatch, cuda, mps, parent, resume, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    run = SimpleNamespace(parent=parent, resume=resume)
    assert finetune._training_device(torch, run) == torch.device(expected)


@pytest.mark.parametrize("legacy_env", [False, True])
@pytest.mark.parametrize("already_kept", [False, True])
def test_scheduled_fork_retains_exact_weights_before_update(tmp_path, monkeypatch, legacy_env, already_kept):
    monkeypatch.delenv("FORK_AT", raising=False)
    if legacy_env:
        monkeypatch.setenv("FORK_AT", "100")
    model = torch.nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    caliper = SimpleNamespace(_CTL=SimpleNamespace(n=99))
    saved = []

    def checkpoint(model, optimizer):
        target = tmp_path / f"checkpoint-{caliper._CTL.n}.pt"
        torch.save(model.state_dict(), target)
        saved.append(caliper._CTL.n)
        return str(target)

    run = SimpleNamespace(parent=None, params={} if legacy_env else {"fork_step": 100},
                          dir=str(tmp_path), checkpoint=checkpoint)
    finetune.register_fork_checkpoint(caliper, run, model, optimizer)
    model.weight.grad = torch.ones_like(model.weight)
    optimizer.step()
    assert saved == []
    expected = model.weight.detach().clone()
    caliper._CTL.n = 100
    kept = tmp_path / "kept/checkpoint-100.pt"
    if already_kept:
        kept.parent.mkdir()
        torch.save(model.state_dict(), kept)
    optimizer.step()
    assert saved == [100]
    assert torch.equal(torch.load(kept, weights_only=True)["weight"], expected)
    assert not torch.equal(model.weight, expected)
    caliper._CTL.n = 101
    optimizer.step()
    assert saved == [100]


def test_each_epoch_uses_every_photo_once():
    count = 24
    for epoch in range(3):
        seen = [image_index(torch, epoch * count + k + 1, count) for k in range(count)]
        assert sorted(seen) == list(range(count))


def test_a_step_has_the_same_random_state_in_every_run():
    a = torch.randn(4, generator=step_generator(torch, 800))
    b = torch.randn(4, generator=step_generator(torch, 800))
    c = torch.randn(4, generator=step_generator(torch, 801))
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_pixels_are_a_512_crop_in_minus_one_to_one():
    img = Image.new("RGB", (1280, 820), (255, 0, 0))
    x, crop = to_pixels(torch, img, step_generator(torch, 1))
    assert x.shape == (3, 512, 512)
    assert float(x.max()) <= 1.0 and float(x.min()) >= -1.0
    # 1280 x 820 scales to 799 x 512, so the crop moves only horizontally
    assert crop["top"] == 0 and 0 <= crop["left"] <= 799 - 512


def test_training_hyperparameters_are_preserved():
    assert RANK == 4
    assert LEARNING_RATE == 1e-4
    assert MAX_GRAD_NORM == 1.0
    assert GUIDANCE == 7.5
    assert NORM_EVERY == 10
    assert DEFAULT_STEPS == 1000
    assert CAPTION == "a coral reef, underwater photograph"


def test_resolve_data_dir_priority(tmp_path: Path, monkeypatch):
    explicit = tmp_path / "explicit"
    env_dir = tmp_path / "from-env"
    assert resolve_data_dir(explicit, env={"CALIPER_SD_NOAA_DIR": str(env_dir)}) == explicit
    assert resolve_data_dir(None, env={"CALIPER_SD_NOAA_DIR": str(env_dir)}) == env_dir
    from caliper_diffusion import noaa

    monkeypatch.setattr(noaa, "download_photos", lambda path: path)
    assert resolve_data_dir(None, env={}, data_dir=tmp_path) == tmp_path / "noaa-photos"


def test_resize_rgb_uint8_and_pixels_to_photo_produce_writable_tensors():
    img = Image.new("RGB", (512, 512), (255, 0, 0))
    arr_256 = resize_rgb_uint8(img, 256)
    arr_128 = resize_rgb_uint8(img, 128)
    assert arr_256.shape == (256, 256, 3) and arr_256.dtype == np.uint8 and arr_256.flags.writeable
    assert arr_128.shape == (128, 128, 3) and arr_128.dtype == np.uint8 and arr_128.flags.writeable
    assert tuple(arr_256[0, 0]) == (255, 0, 0)

    pixels = torch.full((3, 512, 512), -1.0, dtype=torch.float32)
    pixels[0] = 1.0
    photo = pixels_to_photo(pixels, 128)
    assert photo.shape == (128, 128, 3) and photo.dtype == np.uint8 and photo.flags.writeable
    assert tuple(photo[64, 64]) == (255, 0, 0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ = torch.from_numpy(arr_256)
        _ = torch.from_numpy(arr_128)
        _ = torch.from_numpy(photo)
    assert caught == []


def test_format_lora_norms_packs_groups_by_steps():
    cols = [[float(g + c) for g in range(32)] for c in range(3)]
    steps = [0, 10, 20]
    matrix, steps_row = format_lora_norms(cols, steps)
    assert matrix.shape == (32, 3) and matrix.dtype == np.float32 and matrix.flags.writeable
    assert steps_row.shape == (1, 3) and steps_row.dtype == np.float32 and steps_row.flags.writeable
    assert np.allclose(matrix[:, 2], np.arange(2, 34, dtype=np.float32))
    assert np.allclose(steps_row[0], [0.0, 10.0, 20.0])

    with pytest.raises(ValueError, match="at least one"):
        format_lora_norms([], [])
    with pytest.raises(ValueError, match="same length"):
        format_lora_norms([[1.0]], [0, 10])


def test_views_subscribed_waits_for_all_attached_connections_and_native_gids():
    class _Group:
        def __init__(self, gid=None):
            if gid is not None:
                self.gid = gid

    class _View:
        def __init__(self, groups):
            self.groups = groups

    class _Ring:
        def __init__(self, views):
            self.views = views

    class _Server:
        def __init__(self, views, connections, native=True):
            self.ring = _Ring(views)
            if native:
                self.nio = object()
            self._connections = connections

        def stats(self):
            return {"connections": self._connections}

    names = ("sample", "sample_128")
    # Missing gid on native server -> not ready
    srv_no_gid = _Server(
        {"sample": _View({"g": _Group()}), "sample_128": _View({"g": _Group(2)})},
        [{"attached": True, "subscriptions": 2}],
    )
    assert finetune._views_subscribed(srv_no_gid, names) is False

    # Second attached connection (RunConnection) not yet subscribed -> not ready
    srv_partial = _Server(
        {"sample": _View({"g": _Group(1)}), "sample_128": _View({"g": _Group(2)})},
        [{"attached": True, "subscriptions": 0}, {"attached": True, "subscriptions": 2}],
    )
    assert finetune._views_subscribed(srv_partial, names) is False

    # Both attached connections subscribed and gids assigned -> ready
    srv_ready = _Server(
        {"sample": _View({"g": _Group(1)}), "sample_128": _View({"g": _Group(2)})},
        [{"attached": True, "subscriptions": 2}, {"attached": True, "subscriptions": 2}],
    )
    assert finetune._views_subscribed(srv_ready, names) is True


def test_finetune_script_is_directly_runnable():
    script = Path(finetune.__file__).resolve()
    proc = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, check=False)
    assert proc.returncode == 0
    assert "--steps" in proc.stdout
    assert "--sample-every" in proc.stdout
