import numpy as np
import pytest
import rasterio

from kspatial import fusion, raster
from kspatial.fusion import pansharpen, pansharpen_array

from conftest import synthetic_scene, write_tif


# --- Explicit reference implementations, written to follow the papers step by step ---


def explicit_gram_schmidt(ms, pan, low_pan_weights):
    """Gram-Schmidt pan-sharpening as described by Laben & Brower (2000)."""
    n, rows, cols = ms.shape
    X = ms.reshape(n, -1)
    P = pan.ravel()
    mu = X.mean(axis=1)

    # GS1 is the (mean-centred) simulated low-resolution pan.
    gs = [low_pan_weights @ X - low_pan_weights @ mu]
    phi = np.zeros((n, n + 1))
    for k in range(n):
        resid = X[k] - mu[k]
        for j, g in enumerate(gs):
            phi[k, j] = np.cov(X[k], g)[0, 1] / np.var(g, ddof=1)
            resid = resid - phi[k, j] * g
        gs.append(resid)

    # Match the pan's mean and std to GS1, swap it in, and invert the transform.
    gs1 = gs[0]
    gs[0] = (P - P.mean()) / P.std(ddof=1) * gs1.std(ddof=1) + gs1.mean()
    out = np.empty_like(X)
    for k in range(n):
        out[k] = mu[k] + gs[k + 1] + sum(phi[k, j] * gs[j] for j in range(k + 1))
    return out.reshape(n, rows, cols)


def explicit_pca(ms, pan):
    """Principal Component pan-sharpening: replace PC1 with the matched pan, then invert."""
    n, rows, cols = ms.shape
    X = ms.reshape(n, -1)
    mu = X.mean(axis=1, keepdims=True)
    vals, vecs = np.linalg.eigh(np.cov(X))
    V = vecs[:, ::-1]  # descending eigenvalues
    P = pan.ravel()
    if np.cov(V[:, 0] @ (X - mu), P)[0, 1] < 0:
        V[:, 0] *= -1
    pcs = V.T @ (X - mu)
    pcs[0] = (P - P.mean()) / P.std(ddof=1) * pcs[0].std(ddof=1) + pcs[0].mean()
    return (V @ pcs + mu).reshape(n, rows, cols)


@pytest.fixture
def arrays(rng):
    truth = synthetic_scene(rng, n_bands=5, size=40)
    ms = truth.reshape(5, 20, 2, 20, 2).mean(axis=(2, 4)).repeat(2, axis=1).repeat(2, axis=2)
    pan = truth[:3].mean(axis=0) + 4 * rng.standard_normal(truth.shape[1:])
    return ms, pan


def test_gs_matches_explicit_transform(arrays):
    ms, pan = arrays
    w = np.full(ms.shape[0], 1 / ms.shape[0])
    np.testing.assert_allclose(pansharpen_array(ms, pan, method="gs"), explicit_gram_schmidt(ms, pan, w), rtol=1e-9)


def test_gs_band_subset_matches_explicit_transform(arrays):
    ms, pan = arrays
    w = np.array([0.5, 0, 0, 0.5, 0])
    np.testing.assert_allclose(
        pansharpen_array(ms, pan, method="gs", low_pan_bands=[1, 4]), explicit_gram_schmidt(ms, pan, w), rtol=1e-9
    )


def test_gs_regression_matches_explicit_transform(arrays):
    ms, pan = arrays
    fused, params = pansharpen_array(ms, pan, method="gs", low_pan="regression", return_params=True)
    np.testing.assert_allclose(fused, explicit_gram_schmidt(ms, pan, params.weights), rtol=1e-9)
    # The regression weights should reconstruct the pan better than a plain mean.
    X = ms.reshape(ms.shape[0], -1)
    r_reg = np.corrcoef(params.weights @ X, pan.ravel())[0, 1]
    r_mean = np.corrcoef(X.mean(axis=0), pan.ravel())[0, 1]
    assert r_reg >= r_mean


def test_pca_matches_explicit_transform(arrays):
    ms, pan = arrays
    np.testing.assert_allclose(pansharpen_array(ms, pan, method="pca"), explicit_pca(ms, pan), rtol=1e-9)


@pytest.mark.parametrize("method", ["gs", "pca"])
def test_no_detail_means_no_change(arrays, method):
    """If the pan is just the simulated low-res pan (no extra detail), the MS is returned unchanged."""
    ms, _ = arrays
    _, params = pansharpen_array(ms, ms.mean(axis=0), method=method, return_params=True)
    fake_pan = 3 * np.tensordot(params.weights, ms, axes=1) + 7  # any positive linear transform
    np.testing.assert_allclose(pansharpen_array(ms, fake_pan, method=method), ms, rtol=1e-9)


@pytest.mark.parametrize("method", ["gs", "pca"])
def test_fusion_adds_spatial_detail(rng, method):
    truth = synthetic_scene(rng, n_bands=5, size=40)
    ms_up = truth.reshape(5, 20, 2, 20, 2).mean(axis=(2, 4)).repeat(2, axis=1).repeat(2, axis=2)
    pan = truth.mean(axis=0)
    fused = pansharpen_array(ms_up, pan, method=method)
    err_before = np.abs(ms_up - truth).mean()
    err_after = np.abs(fused - truth).mean()
    assert err_after < 0.7 * err_before


def test_mask_and_nan_handling(arrays):
    ms, pan = arrays
    pan = pan.copy()
    pan[:3, :3] = np.nan
    mask = np.ones(pan.shape, bool)
    mask[-2:, :] = False
    fused = pansharpen_array(ms, pan, mask=mask)
    assert np.isnan(fused[:, :3, :3]).all()
    assert np.isnan(fused[:, -2:, :]).all()
    assert np.isfinite(fused[:, 5:-2, :]).all()


def test_invalid_arguments(arrays):
    ms, pan = arrays
    with pytest.raises(ValueError, match="method"):
        pansharpen_array(ms, pan, method="ihs")
    with pytest.raises(ValueError, match="low_pan_bands"):
        pansharpen_array(ms, pan, low_pan_bands=[0])
    with pytest.raises(ValueError, match="does not match"):
        pansharpen_array(ms, pan[:-1])


def test_running_cov_matches_numpy(rng):
    data = rng.standard_normal((4, 1000)) * [[1], [10], [100], [1e4]] + 5000
    rc = fusion._RunningCov(4)
    for chunk in np.array_split(data, 7, axis=1):
        rc.update(chunk)
    np.testing.assert_allclose(rc.mean, data.mean(axis=1))
    np.testing.assert_allclose(rc.cov, np.cov(data), rtol=1e-10)


# --- File-based, block-wise processing ---


@pytest.mark.parametrize("method", ["gs", "pca"])
def test_file_blockwise_equals_in_memory(tmp_path, scene_files, method):
    """Streaming over small, uneven blocks gives the same result as processing the whole array at once."""
    ms_path, pan_path = scene_files
    out = str(tmp_path / f"fused_{method}.tif")
    params = pansharpen(ms_path, pan_path, out, method=method, block_size=23)

    ms_up = str(tmp_path / "ms_up.tif")
    raster.resample(pan_path, ms_path, ms_up, resampling="bilinear")
    with rasterio.open(ms_up) as s:
        ms = s.read().astype("float64")
    with rasterio.open(pan_path) as p:
        pan = p.read().astype("float64")
    expected, expected_params = pansharpen_array(ms, pan, method=method, return_params=True)

    with rasterio.open(out) as dst, rasterio.open(pan_path) as p:
        assert dst.count == 6
        assert dst.crs == p.crs and dst.transform == p.transform and dst.shape == p.shape
        assert dst.tags()["FUSION_METHOD"] == method
        fused = dst.read()
    np.testing.assert_allclose(fused, expected, rtol=1e-5)
    np.testing.assert_allclose(params.gains, expected_params.gains, rtol=1e-9)


def test_file_pan_bands_and_low_pan_bands(tmp_path, scene_files):
    ms_path, pan_path = scene_files
    out = str(tmp_path / "fused.tif")
    params = pansharpen(ms_path, pan_path, out, pan_bands=[1, 2, 3], low_pan_bands=[1, 2, 3])
    np.testing.assert_allclose(params.weights, [1 / 3] * 3 + [0] * 3)


def test_file_cross_crs_and_partial_overlap(tmp_path, rng):
    """MS in UTM and pan in Web Mercator (like Sentinel-2 vs NICFI), with the MS not covering the whole pan."""
    from rasterio.transform import from_origin
    from rasterio.warp import transform_bounds

    truth = synthetic_scene(rng, n_bands=4, size=64)
    pan = truth.astype("float32")
    pan_crs = "EPSG:3857"
    pan_tf = from_origin(3535000, -2870000, 4.77, 4.77)
    pan_path = write_tif(tmp_path / "pan.tif", pan, pan_tf, pan_crs)

    # MS in UTM 36S, covering only the left ~half of the pan footprint, with no nodata set.
    left, bottom, right, top = transform_bounds(pan_crs, "EPSG:32736", 3535000, -2870000 - 64 * 4.77,
                                                3535000 + 64 * 4.77, -2870000)
    ms = (1000 + 100 * rng.standard_normal((5, 32, 16))).astype("float32")  # 320 m tall, 160 m wide
    ms_path = write_tif(tmp_path / "ms.tif", ms, from_origin(left - 20, top + 20, 10, 10), "EPSG:32736")

    out = str(tmp_path / "fused.tif")
    params = pansharpen(ms_path, pan_path, out, block_size=17)
    with rasterio.open(out) as dst:
        fused = dst.read()
        nodata = dst.nodata
    assert dst.crs.to_string() == pan_crs
    invalid = (fused == nodata).all(axis=0)
    assert invalid[:, -10:].all(), "pixels outside the MS footprint must be nodata, not fused zeros"
    assert (~invalid[:, :10]).all()
    assert params.gains.shape == (5,)
    assert np.isfinite(fused[:, ~invalid]).all()


def test_file_respects_input_nodata(tmp_path, scene_files):
    ms_path, pan_path = scene_files
    with rasterio.open(pan_path) as p:
        pan = p.read()
        profile = p.profile
    pan[:, :8, :8] = 0
    nd_path = str(tmp_path / "pan_nd.tif")
    profile.update(nodata=0)
    with rasterio.open(nd_path, "w", **profile) as dst:
        dst.write(pan)

    out = str(tmp_path / "fused.tif")
    pansharpen(ms_path, nd_path, out)
    with rasterio.open(out) as dst:
        fused = dst.read()
    assert (fused[:, :8, :8] == -9999).all()
    assert (fused[:, 8:, 8:] != -9999).all()
