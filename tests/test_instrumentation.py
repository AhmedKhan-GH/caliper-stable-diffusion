from unittest.mock import Mock

import numpy as np
import pytest
import torch
from diffusers import UNet2DConditionModel
from diffusers.models.attention_processor import AttnProcessor, AttnProcessor2_0

from caliper_diffusion.instrumentation import CaptureHooks, conditional_attention, predict_x0, reduce_activation


def test_activation_reduction_excludes_unconditional_branch():
    conditional = torch.tensor([[[3., -3.], [3., -3.]], [[4., -4.], [4., -4.]]])
    batch = torch.stack([torch.full_like(conditional, 1000), conditional]).half()
    spatial, stats = reduce_activation(batch)
    np.testing.assert_array_equal(spatial, np.full((2, 2), 5.))
    np.testing.assert_array_equal(stats["mean"], [0, 0])
    np.testing.assert_array_equal(stats["std"], [3, 4])
    np.testing.assert_array_equal(stats["max"], [3, 4])
    assert spatial.dtype == np.float32
    with pytest.raises(ValueError, match="unconditional"):
        reduce_activation(batch[:1])


def test_clean_prediction_recovers_known_signal_without_sample_mutation():
    x0 = torch.arange(16).reshape(1, 4, 2, 2).float() / 16
    epsilon = torch.full_like(x0, .3)
    alpha = torch.tensor(.2)
    sample = alpha.sqrt() * x0 + (1 - alpha).sqrt() * epsilon
    previous = sample.clone()
    torch.testing.assert_close(predict_x0(sample, epsilon, alpha), x0)
    torch.testing.assert_close(sample, previous)


def test_head_average_matches_prompt_to_prompt_aggregate():
    generator = torch.Generator().manual_seed(5)
    # Two evaluations and three modules stand in for the reference accumulation.
    probabilities = torch.randn((2, 3, 16, 256, 77), generator=generator).softmax(-1)
    observations = np.stack([
        np.stack([conditional_attention(layer, heads=8) for layer in step])
        for step in probabilities
    ])
    # The reference first averages steps, then concatenates module/head axes.
    reference = probabilities[:, :, 8:].mean(0).reshape(-1, 16, 16, 77).mean(0)
    np.testing.assert_allclose(observations.mean((0, 1)).transpose(1, 2, 0), reference.numpy(), rtol=1e-6)
    np.testing.assert_allclose(observations.sum(2), 1, atol=2e-7)


def test_real_diffusers_hook_paths_and_attention_output_equivalence():
    # Meta parameters validate the actual SD 1.5 graph without model weights or inference.
    with torch.device("meta"):
        unet = UNet2DConditionModel(
            sample_size=64, in_channels=4, out_channels=4,
            down_block_types=("CrossAttnDownBlock2D",) * 3 + ("DownBlock2D",),
            up_block_types=("UpBlock2D",) + ("CrossAttnUpBlock2D",) * 3,
            block_out_channels=(320, 640, 1280, 1280), layers_per_block=2,
            cross_attention_dim=768, attention_head_dim=8,
        )
    target = unet.down_blocks[2].attentions[0].transformer_blocks[0].attn2
    target.to_empty(device="cpu")
    generator = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for parameter in target.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * .01)
    hidden = torch.randn((2, 256, 1280), generator=generator)
    context = torch.randn((2, 77, 768), generator=generator)
    target.set_processor(AttnProcessor2_0())
    with torch.no_grad():
        fused_output = target(hidden, encoder_hidden_states=context)
        target.set_processor(AttnProcessor())
        exact_output = target(hidden, encoder_hidden_states=context)
        with CaptureHooks(unet) as capture:
            actual_output = target(hidden, encoder_hidden_states=context)
            assert len(capture.attention) == 5
            assert len(capture.maps) == 18
            assert len(capture.handles) == 20
            observed = capture.attention["down_blocks.2.attentions.0.transformer_blocks.0.attn2"][0]
        torch.testing.assert_close(actual_output, exact_output, rtol=0, atol=0)
        torch.testing.assert_close(actual_output, fused_output, rtol=1e-5, atol=1e-6)
    assert observed.shape == (77, 16, 16)
    assert not unet._forward_hooks and not unet._forward_pre_hooks
    assert not target._forward_hooks


@pytest.mark.parametrize(("live", "cuda", "mps", "expected"), [
    (True, True, False, "cuda"),
    (True, True, True, "cuda"),
    (True, False, True, "mps"),
    (True, False, False, None),
    (False, True, True, "mps"),
    (False, True, False, None),
])
def test_capture_gpu_selection(tmp_path, monkeypatch, live, cuda, mps, expected):
    from diffusers import StableDiffusionPipeline
    from caliper_diffusion import capture

    class StopAfterPlacement(Exception):
        pass

    monkeypatch.delenv("CALIPER_LIVE", raising=False)
    monkeypatch.delenv("CALIPER_RUN_DIR", raising=False)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(capture, "configure_environment", Mock())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)

    check_license = Mock()
    load_pipeline = Mock()
    load_pipeline.return_value.to.side_effect = StopAfterPlacement
    monkeypatch.setattr(capture, "ensure_model_license", check_license)
    monkeypatch.setattr(StableDiffusionPipeline, "from_pretrained", load_pipeline)

    if expected is None:
        with pytest.raises(RuntimeError, match="No model download"):
            capture.run(tmp_path, live=live, with_daam=live)
        check_license.assert_not_called()
        load_pipeline.assert_not_called()
    else:
        with pytest.raises(StopAfterPlacement):
            capture.run(tmp_path, live=live, with_daam=live)
        load_pipeline.return_value.to.assert_called_once_with(torch.device(expected))
    assert list(tmp_path.iterdir()) == []
