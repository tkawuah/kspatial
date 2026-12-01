"""General raster I/O and processing utilities."""

from __future__ import annotations

import os

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import Window

__all__ = ["tiff_to_array", "array_to_tiff", "split_raster", "resample"]


def tiff_to_array(input_file: str, dim_ordering: str = "channels_last", dtype: str = "float32") -> np.ndarray:
    """Read every band of a raster into a 3-D array.

    Parameters
    ----------
    input_file : str
        Path to the raster.
    dim_ordering : {"channels_last", "channels_first"}
        ``(rows, cols, bands)`` or ``(bands, rows, cols)``.
    dtype : str
        Output data type.
    """
    if dim_ordering not in ("channels_last", "channels_first"):
        raise ValueError(f"dim_ordering must be 'channels_last' or 'channels_first', got {dim_ordering!r}")
    with rasterio.open(input_file) as src:
        arr = src.read(out_dtype=dtype)
    if dim_ordering == "channels_last":
        arr = np.moveaxis(arr, 0, -1)
    return arr


def array_to_tiff(
    array: np.ndarray,
    src_raster: str,
    dst_filename: str,
    dim_ordering: str = "channels_last",
    nodata: float | None = None,
    overviews: bool = True,
) -> None:
    """Write an array to a GeoTIFF, taking the CRS and geotransform from a reference raster.

    Parameters
    ----------
    array : ndarray
        2-D ``(rows, cols)`` or 3-D array, in the layout given by ``dim_ordering``.
    src_raster : str
        Reference raster supplying the CRS and geotransform. The array must
        cover the same grid.
    dst_filename : str
        Output path.
    dim_ordering : {"channels_last", "channels_first"}
        Layout of a 3-D ``array``.
    nodata : float, optional
        Nodata value to record in the output.
    overviews : bool
        Build overviews (pyramid layers) for faster display in GIS software.
    """
    array = np.asarray(array)
    if array.ndim == 2:
        array = array[None]
    elif array.ndim == 3:
        if dim_ordering == "channels_last":
            array = np.moveaxis(array, -1, 0)
    else:
        raise ValueError(f"array must be 2-D or 3-D, got shape {array.shape}")

    count, height, width = array.shape
    with rasterio.open(src_raster) as src:
        crs, transform = src.crs, src.transform
        if (height, width) != (src.height, src.width):
            raise ValueError(
                f"Array grid {(height, width)} does not match reference raster {(src.height, src.width)}. "
                "Check dim_ordering."
            )

    profile = dict(
        driver="GTiff",
        width=width,
        height=height,
        count=count,
        dtype=array.dtype.name,
        crs=crs,
        transform=transform,
        nodata=nodata,
        compress="deflate",
        BIGTIFF="IF_SAFER",
    )
    with rasterio.open(dst_filename, "w", **profile) as dst:
        dst.write(array)
        if overviews:
            factors = [f for f in (2, 4, 8, 16, 32) if min(width, height) // f >= 1]
            if factors:
                dst.build_overviews(factors, Resampling.average)


def split_raster(input_file: str, x: int, y: int, output_folder: str) -> list[str]:
    """Split a raster into an ``x`` by ``y`` grid of tiles.

    The tiles share pixel edges exactly and together cover the whole raster.

    Note: :func:`kspatial.fusion.pansharpen` already processes large images
    block by block, so you don't need to split images before fusing them.
    Fusing tiles separately would fit different statistics per tile and cause
    seams.

    Parameters
    ----------
    input_file : str
        Raster to split.
    x : int
        Number of divisions along the x axis (columns).
    y : int
        Number of divisions along the y axis (rows).
    output_folder : str
        Destination folder, created if needed. Tiles are named
        ``tile_{i}_{j}.tif``, where ``i`` is the column index and ``j`` the row
        index, counted from the upper-left.

    Returns
    -------
    list of str
        Paths of the written tiles.
    """
    os.makedirs(output_folder, exist_ok=True)
    paths = []
    with rasterio.open(input_file) as src:
        col_edges = np.linspace(0, src.width, x + 1).round().astype(int)
        row_edges = np.linspace(0, src.height, y + 1).round().astype(int)
        profile = src.profile.copy()
        for i in range(x):
            for j in range(y):
                window = Window(
                    col_edges[i], row_edges[j], col_edges[i + 1] - col_edges[i], row_edges[j + 1] - row_edges[j]
                )
                profile.update(
                    width=int(window.width), height=int(window.height), transform=src.window_transform(window)
                )
                # Block sizes copied from the source may not fit a small tile.
                for key in ("blockxsize", "blockysize", "tiled"):
                    profile.pop(key, None)
                path = os.path.join(output_folder, f"tile_{i}_{j}.tif")
                with rasterio.open(path, "w", **profile) as dst:
                    dst.write(src.read(window=window))
                paths.append(path)
    return paths


def resample(
    ref_path: str,
    src_path: str,
    dst_path: str,
    resampling: str | Resampling = "nearest",
) -> str:
    """Reproject and resample a raster onto the grid of a reference raster.

    The output has exactly the reference's CRS, geotransform, width and
    height, so the two can be compared pixel by pixel.

    Parameters
    ----------
    ref_path : str
        Raster whose grid the output should match.
    src_path : str
        Raster to resample.
    dst_path : str
        Output path.
    resampling : str or rasterio.enums.Resampling
        Resampling kernel, e.g. ``"nearest"``, ``"bilinear"``, ``"cubic"`` or
        ``"average"``.

    Returns
    -------
    str
        ``dst_path``.
    """
    if isinstance(resampling, str):
        resampling = Resampling[resampling]
    with rasterio.open(ref_path) as ref, rasterio.open(src_path) as src:
        profile = src.profile.copy()
        for key in ("blockxsize", "blockysize", "tiled"):
            profile.pop(key, None)
        profile.setdefault("compress", "deflate")
        profile.update(
            driver="GTiff", crs=ref.crs, transform=ref.transform, width=ref.width, height=ref.height,
            BIGTIFF="IF_SAFER",
        )
        with rasterio.open(dst_path, "w", **profile) as dst:
            for b in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, b),
                    destination=rasterio.band(dst, b),
                    resampling=resampling,
                )
            dst.descriptions = src.descriptions
    return dst_path
