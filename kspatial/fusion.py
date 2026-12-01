"""Pixel-level image fusion (pan-sharpening).

Implements Gram-Schmidt (Laben & Brower, 2000) and Principal Component
pan-sharpening, as used in Awuah et al. (2024) to fuse Sentinel-2 with
Planet-NICFI mosaics:

    Awuah, K.T., Aplin, P., Powell, I., Smit, I.P.J. (2024). Testing the Fusion
    of Sentinel-2 and Planet-NICFI Mosaics for Land Cover Classification in a
    Heterogeneous African Savannah. Preprints. doi:10.20944/preprints202412.2420.v1

Algorithm (Section 2.5 of the paper)
------------------------------------
1. A high-resolution panchromatic band is simulated from the high-resolution
   image (e.g. the mean of the four Planet bands).
2. A low-resolution panchromatic band is simulated from the multispectral
   image (upsampled onto the pan grid).
3. Gram-Schmidt (or PCA) is applied to [low-res pan, MS bands...], with the
   low-res pan as the first component.
4. The high-res pan is adjusted to the mean and standard deviation of that
   first component (histogram matching).
5. The first component is replaced with the adjusted pan and the transform is
   inverted, giving the multispectral bands at high resolution.

Implementation note
-------------------
Steps 3-5 never need the full set of transformed bands. Only the first
component is replaced, so every other component cancels in the inverse
transform. The result reduces exactly to a "component substitution" form
(Aiazzi et al., 2007; Vivone et al., 2015):

    fused_k = MS_k + g_k * (P_matched - P_low)

GS uses g_k = cov(MS_k, P_low) / var(P_low). PCA uses g_k = v_k, the first
eigenvector of the MS covariance matrix, with P_low = PC1. Both depend only
on the joint mean and covariance of [pan, MS bands]. :func:`pansharpen` collects
those in a single block-wise pass and then writes the output block by block,
so memory use is bounded by ``block_size`` regardless of the image size, and
the image-wide statistics mean there are no seams between blocks. (Splitting
the image with :func:`kspatial.raster.split_raster` and fusing tiles one at a
time would fit different statistics per tile and produce visible seams.)

The test suite checks this formulation against an explicit, textbook
Gram-Schmidt orthogonalisation and inverse.

References
----------
Laben, C.A., Brower, B.V. (2000). Process for enhancing the spatial resolution
    of multispectral imagery using pan-sharpening. US Patent 6,011,875.
Aiazzi, B., Baronti, S., Selva, M. (2007). Improving component substitution
    pansharpening through multivariate regression of MS+Pan data. IEEE TGRS,
    45(10), 3230-3239.
Vivone, G. et al. (2015). A critical comparison among pansharpening
    algorithms. IEEE TGRS, 53(5), 2565-2586.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

__all__ = ["FusionParams", "pansharpen", "pansharpen_array"]

_METHODS = ("gs", "pca")
_LOW_PAN = ("mean", "regression")


@dataclass(frozen=True)
class FusionParams:
    """Fitted fusion coefficients.

    Attributes
    ----------
    method : str
        ``"gs"`` or ``"pca"``.
    weights : ndarray, shape (n_bands,)
        Linear weights that build the low-resolution pan from the MS bands
        (``P_low = weights @ MS``). For PCA this is the first eigenvector.
    gains : ndarray, shape (n_bands,)
        Per-band injection gains ``g_k``.
    pan_scale, pan_offset : float
        Histogram-matching coefficients: ``P_matched = pan_scale * P + pan_offset``.
    """

    method: str
    weights: np.ndarray
    gains: np.ndarray
    pan_scale: float
    pan_offset: float

    def apply(self, ms: np.ndarray, pan: np.ndarray) -> np.ndarray:
        """Fuse ``ms`` (bands, rows, cols) with ``pan`` (rows, cols)."""
        pan_low = np.tensordot(self.weights, ms, axes=1)
        detail = self.pan_scale * pan + self.pan_offset - pan_low
        return ms + self.gains[:, None, None] * detail[None]


class _RunningCov:
    """Streaming mean and covariance using the pairwise update of Chan et al.

    This is numerically stable for large images, unlike accumulating raw
    sums of squares.
    """

    def __init__(self, n_vars: int):
        self.n = 0
        self.mean = np.zeros(n_vars)
        self._m2 = np.zeros((n_vars, n_vars))

    def update(self, x: np.ndarray) -> None:
        """Add samples ``x`` with shape (n_vars, n_samples)."""
        nb = x.shape[1]
        if nb == 0:
            return
        x = np.asarray(x, dtype=np.float64)
        mean_b = x.mean(axis=1)
        d = x - mean_b[:, None]
        n = self.n + nb
        delta = mean_b - self.mean
        self._m2 += d @ d.T + np.outer(delta, delta) * (self.n * nb / n)
        self.mean += delta * (nb / n)
        self.n = n

    @property
    def cov(self) -> np.ndarray:
        if self.n < 2:
            raise ValueError("Not enough valid pixels to estimate statistics.")
        return self._m2 / (self.n - 1)


def _band_index(bands: Sequence[int] | None, n: int, name: str) -> np.ndarray:
    """Convert 1-based band numbers to a 0-based index array."""
    if bands is None:
        return np.arange(n)
    idx = np.asarray(bands, dtype=int) - 1
    if idx.size == 0 or idx.min() < 0 or idx.max() >= n:
        raise ValueError(f"{name} must be 1-based band numbers in [1, {n}], got {list(bands)}")
    return idx


def _fit(
    mean: np.ndarray,
    cov: np.ndarray,
    method: str,
    low_pan: str,
    low_pan_bands: Sequence[int] | None,
) -> FusionParams:
    """Derive fusion coefficients from the joint statistics of [pan, MS_1..MS_n]."""
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    if low_pan not in _LOW_PAN:
        raise ValueError(f"low_pan must be one of {_LOW_PAN}, got {low_pan!r}")

    n_ms = mean.size - 1
    var_pan = cov[0, 0]
    c_mp = cov[1:, 0]  # cov(MS_k, pan)
    c_mm = cov[1:, 1:]  # cov(MS_j, MS_k)
    if var_pan <= 0:
        raise ValueError("Panchromatic band has zero variance over the valid pixels.")

    if method == "gs":
        sel = _band_index(low_pan_bands, n_ms, "low_pan_bands")
        weights = np.zeros(n_ms)
        if low_pan == "mean":
            weights[sel] = 1.0 / sel.size
        else:
            # Least-squares weights so that P_low best approximates the pan
            # (the adaptive "GSA" idea of Aiazzi et al., 2007).
            weights[sel] = np.linalg.lstsq(c_mm[np.ix_(sel, sel)], c_mp[sel], rcond=None)[0]
    else:
        _, vecs = np.linalg.eigh(c_mm)
        weights = vecs[:, -1]
        # The eigenvector's sign is arbitrary. Flip it so PC1 correlates
        # positively with the pan; otherwise the pan detail is injected
        # with inverted contrast.
        if weights @ c_mp < 0:
            weights = -weights

    var_low = weights @ c_mm @ weights
    if var_low <= 0:
        raise ValueError("Simulated low-resolution pan has zero variance.")

    # For GS this is cov(MS_k, P_low) / var(P_low). For PCA it equals the
    # eigenvector itself, since c_mm @ v = lambda * v and var(PC1) = lambda.
    gains = (c_mm @ weights) / var_low
    pan_scale = float(np.sqrt(var_low / var_pan))
    pan_offset = float(weights @ mean[1:] - pan_scale * mean[0])
    return FusionParams(method, weights, gains, pan_scale, pan_offset)


def _valid_mask(data: np.ndarray, masks: np.ndarray | None, nodata: float | None) -> np.ndarray:
    """Pixels valid in all bands. ``data`` and ``masks`` have shape (bands, rows, cols)."""
    valid = np.isfinite(data).all(axis=0)
    if nodata is not None:
        valid &= ~(data == nodata).any(axis=0)
    elif masks is not None:
        valid &= (masks > 0).all(axis=0)
    return valid


def pansharpen_array(
    ms: np.ndarray,
    pan: np.ndarray,
    method: str = "gs",
    low_pan: str = "mean",
    low_pan_bands: Sequence[int] | None = None,
    mask: np.ndarray | None = None,
    return_params: bool = False,
):
    """Pan-sharpen in-memory arrays that are already on the same grid.

    Parameters
    ----------
    ms : ndarray, shape (bands, rows, cols)
        Multispectral image, already resampled onto the pan grid.
    pan : ndarray, shape (rows, cols) or (pan_bands, rows, cols)
        High-resolution band. A 3-D array is averaged over its first axis
        to simulate a panchromatic band.
    method : {"gs", "pca"}
        Gram-Schmidt or Principal Component substitution.
    low_pan : {"mean", "regression"}
        GS only. How the low-resolution pan is simulated from the MS bands:
        the plain average, or least-squares weights fitted against the pan.
    low_pan_bands : sequence of int, optional
        GS only. 1-based MS band numbers used to simulate the low-resolution
        pan. Defaults to all bands.
    mask : ndarray of bool, shape (rows, cols), optional
        Pixels to use. Non-finite pixels are always excluded. Excluded pixels
        are NaN in the output.
    return_params : bool
        Also return the fitted :class:`FusionParams`.

    Returns
    -------
    fused : ndarray, shape (bands, rows, cols), float64
    params : FusionParams
        Only returned if ``return_params`` is True.
    """
    ms = np.asarray(ms, dtype=np.float64)
    pan = np.asarray(pan, dtype=np.float64)
    if ms.ndim != 3:
        raise ValueError(f"ms must be 3-D (bands, rows, cols), got shape {ms.shape}")
    if pan.ndim == 3:
        pan = pan.mean(axis=0)
    if pan.shape != ms.shape[1:]:
        raise ValueError(f"pan shape {pan.shape} does not match ms grid {ms.shape[1:]}")

    valid = np.isfinite(ms).all(axis=0) & np.isfinite(pan)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)

    stats = _RunningCov(ms.shape[0] + 1)
    stats.update(np.vstack([pan[valid][None], ms[:, valid]]))
    params = _fit(stats.mean, stats.cov, method, low_pan, low_pan_bands)

    fused = params.apply(ms, pan)
    fused[:, ~valid] = np.nan
    return (fused, params) if return_params else fused


def _windows(width: int, height: int, block_size: int) -> Iterator[Window]:
    for row in range(0, height, block_size):
        for col in range(0, width, block_size):
            yield Window(col, row, min(block_size, width - col), min(block_size, height - row))


def pansharpen(
    ms_path: str,
    pan_path: str,
    dst_path: str,
    method: str = "gs",
    pan_bands: Sequence[int] | None = None,
    low_pan: str = "mean",
    low_pan_bands: Sequence[int] | None = None,
    resampling: str | Resampling = "bilinear",
    ms_nodata: float | None = None,
    pan_nodata: float | None = None,
    dst_nodata: float = -9999.0,
    block_size: int = 1024,
    **creation_options,
) -> FusionParams:
    """Pan-sharpen a multispectral raster with a higher-resolution raster.

    The multispectral image is reprojected and resampled on the fly onto the
    grid of ``pan_path`` (its CRS, transform and size), so the inputs need not
    share a CRS. For example, Sentinel-2 in UTM and Planet-NICFI in Web
    Mercator are handled directly. The output is a float32 GeoTIFF on the pan
    grid, with as many bands as ``ms_path`` and the same units.

    Processing is block-wise in two passes (statistics, then output), so
    arbitrarily large images can be fused without splitting them first.

    Parameters
    ----------
    ms_path : str
        Low-resolution multispectral raster (e.g. Sentinel-2, 10 bands).
    pan_path : str
        High-resolution raster (e.g. Planet-NICFI, 4 bands). Its bands are
        averaged to simulate a panchromatic band, as in the paper.
    dst_path : str
        Output GeoTIFF path.
    method : {"gs", "pca"}
        Gram-Schmidt (default) or Principal Component substitution.
    pan_bands : sequence of int, optional
        1-based bands of ``pan_path`` to average into the pan. Defaults to all.
    low_pan : {"mean", "regression"}
        GS only. How the low-resolution pan is simulated from the MS bands.
        ``"mean"`` (default) is classic Gram-Schmidt. ``"regression"`` fits
        least-squares weights against the high-resolution pan.
    low_pan_bands : sequence of int, optional
        GS only. 1-based MS bands used to simulate the low-resolution pan.
        Defaults to all. Picking the bands that spectrally match ``pan_bands``
        (e.g. Sentinel-2 B2, B3, B4, B8 for Planet B, G, R, NIR) gives both
        pans the same spectral make-up.
    resampling : str or rasterio.enums.Resampling
        Kernel used to upsample the MS image onto the pan grid.
    ms_nodata, pan_nodata : float, optional
        Override the nodata values stored in the input files.
    dst_nodata : float
        Nodata value of the output.
    block_size : int
        Size in pixels of the square blocks processed at a time.
    **creation_options
        Extra GeoTIFF creation options, overriding the defaults
        (tiled, deflate-compressed, BIGTIFF if needed).

    Returns
    -------
    FusionParams
        The fitted coefficients. They are also written to the output's
        metadata tags.
    """
    if isinstance(resampling, str):
        resampling = Resampling[resampling]

    with rasterio.open(pan_path) as pan_src, rasterio.open(ms_path) as ms_src:
        if pan_src.crs is None or ms_src.crs is None:
            raise ValueError("Both inputs must have a CRS so they can be co-registered.")

        pan_idx = (_band_index(pan_bands, pan_src.count, "pan_bands") + 1).tolist()
        ms_idx = list(range(1, ms_src.count + 1))

        vrt_kwargs = dict(
            crs=pan_src.crs,
            transform=pan_src.transform,
            width=pan_src.width,
            height=pan_src.height,
            resampling=resampling,
        )
        use_alpha = ms_nodata is None and ms_src.nodata is None
        if ms_nodata is not None:
            vrt_kwargs.update(src_nodata=ms_nodata, nodata=ms_nodata)
        elif use_alpha:
            # No nodata: use an alpha band so pixels outside the MS footprint
            # are masked rather than read as zeros. The per-band masks then
            # report "all valid", so the alpha band itself is read below.
            vrt_kwargs.update(add_alpha=True)

        with WarpedVRT(ms_src, **vrt_kwargs) as ms_vrt:

            def read_block(window):
                pan_data = pan_src.read(pan_idx, window=window, out_dtype="float64")
                # With an explicit nodata override, test values directly.
                # Otherwise use the file's own masks.
                pan_masks = None if pan_nodata is not None else pan_src.read_masks(pan_idx, window=window)
                ms_data = ms_vrt.read(ms_idx, window=window, out_dtype="float64")
                if ms_nodata is not None:
                    ms_masks = None
                elif use_alpha:
                    ms_masks = ms_vrt.read(ms_vrt.count, window=window)[None]
                else:
                    ms_masks = ms_vrt.read_masks(ms_idx, window=window)
                valid = _valid_mask(pan_data, pan_masks, pan_nodata) & _valid_mask(ms_data, ms_masks, ms_nodata)
                return ms_data, pan_data.mean(axis=0), valid

            windows = list(_windows(pan_src.width, pan_src.height, block_size))

            # Pass 1: image-wide joint statistics of [pan, MS bands].
            stats = _RunningCov(len(ms_idx) + 1)
            for window in windows:
                ms_data, pan_data, valid = read_block(window)
                stats.update(np.vstack([pan_data[valid][None], ms_data[:, valid]]))
            params = _fit(stats.mean, stats.cov, method, low_pan, low_pan_bands)

            # Pass 2: apply and write.
            profile = dict(
                driver="GTiff",
                width=pan_src.width,
                height=pan_src.height,
                count=len(ms_idx),
                dtype="float32",
                crs=pan_src.crs,
                transform=pan_src.transform,
                nodata=dst_nodata,
                tiled=True,
                blockxsize=256,
                blockysize=256,
                compress="deflate",
                predictor=3,
                BIGTIFF="IF_SAFER",
            )
            profile.update(creation_options)
            with rasterio.open(dst_path, "w", **profile) as dst:
                for window in windows:
                    ms_data, pan_data, valid = read_block(window)
                    fused = params.apply(ms_data, pan_data)
                    fused[:, ~valid] = dst_nodata
                    dst.write(fused.astype("float32"), window=window)

                for i, desc in enumerate(ms_src.descriptions, start=1):
                    if desc:
                        dst.set_band_description(i, desc)
                dst.update_tags(
                    FUSION_METHOD=params.method,
                    FUSION_LOW_PAN_WEIGHTS=" ".join(f"{w:.6g}" for w in params.weights),
                    FUSION_GAINS=" ".join(f"{g:.6g}" for g in params.gains),
                    FUSION_PAN_SCALE=f"{params.pan_scale:.6g}",
                    FUSION_PAN_OFFSET=f"{params.pan_offset:.6g}",
                    FUSION_N_PIXELS=str(stats.n),
                )
    return params
