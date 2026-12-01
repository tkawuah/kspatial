"""kspatial: functions for remote sensing image processing and geospatial analysis."""

from importlib.metadata import PackageNotFoundError, version

from . import fusion, quality, raster, vector
from .fusion import pansharpen, pansharpen_array
from .raster import array_to_tiff, resample, split_raster, tiff_to_array

try:
    __version__ = version("kspatial")
except PackageNotFoundError:  # running from a source checkout without installing
    __version__ = "unknown"

__all__ = [
    "fusion",
    "quality",
    "raster",
    "vector",
    "pansharpen",
    "pansharpen_array",
    "array_to_tiff",
    "resample",
    "split_raster",
    "tiff_to_array",
]
