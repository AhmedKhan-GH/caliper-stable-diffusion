import numpy as np
import pytest

from caliper_diffusion.attribution import cumulative_daam, daam_global, factor_of


def test_factors_match_the_reference_latent():
    assert [factor_of(side) for side in (64, 32, 16, 8)] == [1, 2, 4, 8]


def test_global_map_skips_the_eight_by_eight_layer_and_averages_layer_heads():
    sums = {
        "a": np.ones((2, 3, 64, 64), np.float32),
        "b": np.full((2, 3, 16, 16), 3.0, np.float32),
        "mid": np.full((2, 3, 8, 8), 1000.0, np.float32),
    }
    result = daam_global(sums)
    assert result.shape == (3, 64, 64)
    np.testing.assert_allclose(result, 2.0, rtol=1e-5)


def test_bicubic_undershoot_is_clamped_at_zero():
    spike = np.zeros((1, 1, 16, 16), np.float32)
    spike[0, 0, 8, 8] = 1.0
    assert daam_global({"layer": spike}).min() >= 0


def test_cumulative_ends_at_the_global_map_of_all_evaluations():
    rng = np.random.default_rng(0)
    maps = {"a": rng.random((4, 2, 3, 32, 32), np.float32), "b": rng.random((4, 2, 3, 16, 16), np.float32)}
    cumulative = cumulative_daam(maps)
    assert cumulative.shape == (4, 3, 64, 64)
    np.testing.assert_allclose(cumulative[-1], daam_global({k: v.sum(0) for k, v in maps.items()}), rtol=1e-5)


def test_only_the_skipped_factor_fails():
    with pytest.raises(ValueError, match="skipped factor"):
        daam_global({"mid": np.ones((1, 1, 8, 8), np.float32)})
