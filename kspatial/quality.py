"""Image-quality metrics for assessing fused images (Section 2.6 of Awuah et al., 2024).

Both functions compare a reference image with a test image on the same grid.
To assess pan-sharpening, the reference is usually the multispectral image
resampled onto the fused grid (see :func:`kspatial.raster.resample`).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter

__all__ = ["band_correlation", "ssim"]


def _as_bands(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 2:
        return a[None]
    if a.ndim != 3:
        raise ValueError(f"Expected a 2-D or 3-D (bands, rows, cols) array, got shape {a.shape}")
    return a


def _common_valid(x: np.ndarray, y: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    if x.shape != y.shape:
        raise ValueError(f"Shapes differ: {x.shape} vs {y.shape}")
    valid = np.isfinite(x) & np.isfinite(y)
    if mask is not None:
        valid &= np.broadcast_to(np.asarray(mask, dtype=bool), x.shape)
    return valid


def band_correlation(reference: np.ndarray, test: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Pearson correlation coefficient between corresponding bands (Equation 1).

    Parameters
    ----------
    reference, test : ndarray, shape (bands, rows, cols) or (rows, cols)
    mask : ndarray of bool, optional
        Pixels to include. Non-finite pixels are always excluded.

    Returns
    -------
    ndarray, shape (bands,)
    """
    x, y = _as_bands(reference), _as_bands(test)
    valid = _common_valid(x, y, mask)
    return np.array([np.corrcoef(xb[vb], yb[vb])[0, 1] for xb, yb, vb in zip(x, y, valid)])


def ssim(
    reference: np.ndarray,
    test: np.ndarray,
    win_size: int = 9,
    data_range: float | None = None,
    k1: float = 0.01,
    k2: float = 0.03,
    mask: np.ndarray | None = None,
    full: bool = False,
):
    """Structural Similarity Index (Wang et al., 2004; Equation 2) over a moving window.

    Local statistics are computed over a ``win_size`` x ``win_size`` square
    window (9 x 9 in the paper). Invalid pixels (non-finite, or outside
    ``mask``) are left out of the local statistics instead of being treated
    as zeros, so nodata edges do not bias SSIM nearby.

    Parameters
    ----------
    reference, test : ndarray, shape (bands, rows, cols) or (rows, cols)
    win_size : int
        Side length of the moving window, in pixels.
    data_range : float, optional
        Dynamic range used for the stabilising constants C1 = (k1*L)^2 and
        C2 = (k2*L)^2. Defaults to max - min of each reference band.
    k1, k2 : float
        Stabilising constants from Wang et al. (2004).
    mask : ndarray of bool, optional
        Pixels to include.
    full : bool
        If True, return the per-pixel SSIM map (NaN at invalid pixels). Use it
        to summarise SSIM by land cover class, as in Figure 4B of the paper.

    Returns
    -------
    ndarray
        The mean SSIM per band, shape (bands,). With ``full=True``, the SSIM
        map, shape (bands, rows, cols).
    """
    x, y = _as_bands(reference), _as_bands(test)
    valid = _common_valid(x, y, mask)

    maps = np.empty_like(x)
    for b in range(x.shape[0]):
        v = valid[b]
        w = v.astype(np.float64)
        xb = np.where(v, x[b], 0.0)
        yb = np.where(v, y[b], 0.0)
        L = data_range if data_range is not None else float(xb[v].max() - xb[v].min())
        c1, c2 = (k1 * L) ** 2, (k2 * L) ** 2

        def local_mean(a):
            return uniform_filter(a, size=win_size, mode="reflect")

        with np.errstate(invalid="ignore", divide="ignore"):
            count = local_mean(w)
            mx = local_mean(xb) / count
            my = local_mean(yb) / count
            sxx = local_mean(xb * xb) / count - mx * mx
            syy = local_mean(yb * yb) / count - my * my
            sxy = local_mean(xb * yb) / count - mx * my
            s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx**2 + my**2 + c1) * (sxx + syy + c2))
        s[~v] = np.nan
        maps[b] = s

    return maps if full else np.nanmean(maps.reshape(maps.shape[0], -1), axis=1)
