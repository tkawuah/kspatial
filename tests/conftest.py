import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin


def synthetic_scene(rng, n_bands=6, size=64):
    """A high-resolution "truth" scene with correlated bands and spatial structure."""
    yy, xx = np.mgrid[0:size, 0:size] / size
    base = np.stack(
        [np.sin(6 * xx + k) * np.cos(4 * yy - k) + 0.3 * rng.standard_normal((size, size)) for k in range(3)]
    )
    mixing = rng.uniform(0.2, 1.0, size=(n_bands, 3))
    return 1000 + 300 * np.tensordot(mixing, base, axes=1)


def write_tif(path, data, transform, crs, nodata=None):
    count, height, width = data.shape
    with rasterio.open(
        path, "w", driver="GTiff", width=width, height=height, count=count, dtype=data.dtype.name,
        crs=crs, transform=transform, nodata=nodata,
    ) as dst:
        dst.write(data)
    return str(path)


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def scene_files(tmp_path, rng):
    """Pan at 5 m and MS at 10 m on aligned grids (MS = 2x2 block average of the truth)."""
    truth = synthetic_scene(rng, n_bands=6, size=64)
    pan = truth[:4] + 5 * rng.standard_normal(truth[:4].shape)  # 4-band "Planet"
    ms = truth.reshape(6, 32, 2, 32, 2).mean(axis=(2, 4))  # 6-band "Sentinel-2"
    crs = "EPSG:32736"
    pan_path = write_tif(tmp_path / "pan.tif", pan.astype("float32"), from_origin(500000, 7240000, 5, 5), crs)
    ms_path = write_tif(tmp_path / "ms.tif", ms.astype("float32"), from_origin(500000, 7240000, 10, 10), crs)
    return ms_path, pan_path
