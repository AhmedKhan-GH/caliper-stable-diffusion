import torch
from PIL import Image

from caliper_diffusion.finetune import image_index, step_generator, to_pixels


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
