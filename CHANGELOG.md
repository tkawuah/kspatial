# Changelog

## 0.1.0 (2026-11-30)

### Added
- `kspatial.fusion`: Gram-Schmidt and Principal Component pan-sharpening (`pansharpen` for files, `pansharpen_array` for in-memory arrays), with block-wise processing, on-the-fly reprojection of the multispectral image onto the pan grid, and nodata handling.
- `kspatial.quality`: `band_correlation` and moving-window `ssim` for assessing fusion quality.
- Test suite under `tests/`.

### Changed
- Raster functions now use `rasterio` instead of the GDAL Python bindings. `rasterio` installs from pip with GDAL bundled.
- `resample(ref_path, src_path, dst_path, resampling="nearest")` now matches the reference raster's CRS, transform and extent, not just its width and height. The `resample_Alg` argument is replaced by `resampling`, which takes a name such as `"bilinear"` or a `rasterio.enums.Resampling` value.
- `split_raster` now names tiles `tile_{i}_{j}.tif`, so names no longer collide (e.g. `tile1` + `11` vs `tile11` + `1`). It splits on exact pixel boundaries and returns the tile paths.
- `array_to_tiff` gained `dim_ordering`, `nodata` and `overviews` arguments.
- Packaging moved from `setup.py` / `requirements.txt` to `pyproject.toml`. Requires Python >= 3.9.

### Fixed
- `array_to_tiff` swapped width and height, which corrupted non-square rasters.
- The package could not be installed (`setup.py` referenced an undefined name and a deleted `README.txt`, and `osgeo` is not a pip package).

## 0.0.1 (2021-12-17)
- First release.
