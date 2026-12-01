import numpy as np
import pytest

from kspatial.quality import band_correlation, ssim


def test_identical_images(rng):
    x = rng.uniform(0, 1000, (3, 30, 30))
    np.testing.assert_allclose(band_correlation(x, x), 1.0)
    np.testing.assert_allclose(ssim(x, x), 1.0)


def test_correlation_matches_numpy(rng):
    x = rng.standard_normal((2, 20, 20))
    y = x + rng.standard_normal((2, 20, 20))
    expected = [np.corrcoef(x[b].ravel(), y[b].ravel())[0, 1] for b in range(2)]
    np.testing.assert_allclose(band_correlation(x, y), expected)


def test_ssim_matches_scikit_image(rng):
    skm = pytest.importorskip("skimage.metrics")
    x = rng.uniform(0, 1, (50, 60))
    y = x + 0.2 * rng.standard_normal(x.shape)
    ours = ssim(x, y, win_size=9, data_range=1.0, full=True)[0]
    _, ref = skm.structural_similarity(
        x, y, win_size=9, data_range=1.0, gaussian_weights=False, use_sample_covariance=False, full=True
    )
    pad = 4  # skimage handles the borders differently; compare the interior
    np.testing.assert_allclose(ours[pad:-pad, pad:-pad], ref[pad:-pad, pad:-pad], rtol=1e-8, atol=1e-10)


def test_ssim_ignores_invalid_pixels(rng):
    x = rng.uniform(0, 1, (30, 30))
    y = x.copy()
    y[:5, :5] = np.nan
    m = ssim(x, y, full=True)[0]
    assert np.isnan(m[:5, :5]).all()
    np.testing.assert_allclose(m[~np.isnan(m)], 1.0)
