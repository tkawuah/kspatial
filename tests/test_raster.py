import numpy as np
import rasterio
from rasterio.transform import from_origin

from kspatial import raster

from conftest import write_tif


def make_raster(tmp_path, shape=(3, 40, 70)):
    data = np.arange(np.prod(shape), dtype="float32").reshape(shape)
    path = write_tif(tmp_path / "src.tif", data, from_origin(0, 1000, 10, 10), "EPSG:32736")
    return path, data


def test_tiff_array_roundtrip_non_square(tmp_path):
    path, data = make_raster(tmp_path)
    arr = raster.tiff_to_array(path)
    assert arr.shape == (40, 70, 3)
    out = str(tmp_path / "out.tif")
    raster.array_to_tiff(arr, path, out)
    with rasterio.open(out) as dst, rasterio.open(path) as src:
        assert dst.shape == src.shape and dst.transform == src.transform and dst.crs == src.crs
        np.testing.assert_array_equal(dst.read(), data)


def test_array_to_tiff_2d(tmp_path):
    path, data = make_raster(tmp_path)
    out = str(tmp_path / "out.tif")
    raster.array_to_tiff(data[0], path, out)
    with rasterio.open(out) as dst:
        assert dst.count == 1
        np.testing.assert_array_equal(dst.read(1), data[0])


def test_split_raster_covers_everything(tmp_path):
    path, data = make_raster(tmp_path)
    paths = raster.split_raster(path, 3, 2, str(tmp_path / "tiles"))
    assert len(paths) == 6 and len(set(paths)) == 6
    total = 0
    with rasterio.open(path) as src:
        for p in paths:
            with rasterio.open(p) as t:
                row, col = src.index(t.transform.c + 1, t.transform.f - 1)
                np.testing.assert_array_equal(t.read(), data[:, row:row + t.height, col:col + t.width])
                total += t.width * t.height
    assert total == 40 * 70


def test_resample_matches_reference_grid(tmp_path):
    path, data = make_raster(tmp_path)
    ref = write_tif(tmp_path / "ref.tif", np.zeros((1, 80, 140), "float32"), from_origin(0, 1000, 5, 5), "EPSG:32736")
    out = str(tmp_path / "res.tif")
    raster.resample(ref, path, out, resampling="nearest")
    with rasterio.open(out) as dst, rasterio.open(ref) as r:
        assert dst.shape == r.shape and dst.transform == r.transform and dst.crs == r.crs
        assert dst.count == 3
        np.testing.assert_array_equal(dst.read()[:, ::2, ::2], data)
