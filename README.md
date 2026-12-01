# kspatial

A collection of Python functions for remote sensing image processing and geospatial analysis.

| Module | Contents |
| --- | --- |
| `kspatial.raster` | Raster I/O (`tiff_to_array`, `array_to_tiff`), tiling (`split_raster`), and grid alignment (`resample`) |
| `kspatial.fusion` | Pan-sharpening / multi-sensor image fusion: Gram-Schmidt and Principal Component (`pansharpen`, `pansharpen_array`) |
| `kspatial.quality` | Fusion quality metrics: per-band correlation and moving-window SSIM (`band_correlation`, `ssim`) |

## Installation

```bash
pip install git+https://github.com/tkawuah/kspatial.git
```

or, for development, from a clone:

```bash
git clone https://github.com/tkawuah/kspatial.git
cd kspatial
pip install -e ".[test]"
pytest
```

Dependencies are `numpy`, `scipy` and `rasterio`. Rasterio's wheels bundle GDAL, so no separate GDAL install is needed.

## Fusing Sentinel-2 and Planet-NICFI imagery

`pansharpen` reproduces the image fusion workflow of [Awuah et al. (2024)](https://doi.org/10.20944/preprints202412.2420.v1):

1. A high-resolution pan band is simulated as the mean of the Planet bands.
2. A low-resolution pan band is simulated from the Sentinel-2 bands.
3. The Gram-Schmidt (or PCA) transform is applied.
4. The pan is histogram-matched to the first component and swapped in.
5. The transform is inverted.

```python
from kspatial import pansharpen

params = pansharpen(
    ms_path="sentinel2_10bands.tif",  # B2 B3 B4 B5 B6 B7 B8 B8A B11 B12 (20 m bands already at 10 m)
    pan_path="planet_nicfi.tif",      # B G R NIR, 4.77 m
    dst_path="fused_gs.tif",
    method="gs",                      # or "pca"
)
print(params.gains)                   # per-band injection gains (also stored in the GeoTIFF tags)
```

Notes:

- **No pre-alignment needed.** Sentinel-2 is reprojected and resampled on the fly onto the Planet grid (`resampling="bilinear"` by default), so UTM and Web Mercator inputs can be used as they are. Co-registration is still up to you: in the paper both images were co-registered to WorldView-3 first.
- **Large images.** Processing runs block by block in two passes: first image-wide statistics, then the output. Memory use is bounded by `block_size`, and there is no need to split the image first. Fusing `split_raster` tiles separately would fit different statistics per tile and produce visible seams.
- **Choosing the low-resolution pan.** By default it is the mean of all multispectral bands (classic Gram-Schmidt). This is the setting used in the paper (done in ENVI), so leave the default to reproduce it. To give both pans the same spectral make-up, average only the Sentinel-2 bands that match Planet's, e.g. `low_pan_bands=[1, 2, 3, 7]` for B2, B3, B4, B8 in the band order above. `low_pan="regression"` fits the weights by least squares instead (adaptive GS).
- **Nodata.** Nodata values and masks are read from the files. Use `ms_nodata` / `pan_nodata` to override them.

### Assessing fusion quality

```python
from kspatial import raster, quality

# Put the original Sentinel-2 on the fused grid using the same resampling kernel.
raster.resample("fused_gs.tif", "sentinel2_10bands.tif", "s2_on_fused_grid.tif", resampling="bilinear")

s2 = raster.tiff_to_array("s2_on_fused_grid.tif", dim_ordering="channels_first")
fused = raster.tiff_to_array("fused_gs.tif", dim_ordering="channels_first")
valid = fused[0] != -9999

cc = quality.band_correlation(s2, fused, mask=valid)                        # Equation 1, per band
ssim_map = quality.ssim(s2, fused, win_size=9, mask=valid, full=True)       # Equation 2, 9 x 9 window
```

`ssim_map` has shape `(bands, rows, cols)`. Average it over bands and summarise it within land cover polygons to reproduce the per-class comparison in Figure 4B.

### Method notes

Because only the first component is replaced, the Gram-Schmidt inverse transform reduces exactly to `fused_k = MS_k + g_k * (pan_matched - pan_low)`, where `g_k = cov(MS_k, pan_low) / var(pan_low)` (Aiazzi et al., 2007). The PCA variant has the same form, with `g_k` equal to the first eigenvector. This is what lets the computation stream over blocks. The test suite checks the implementation against an explicit Gram-Schmidt orthogonalisation and inverse, and against an explicit PCA forward and inverse transform.

## Citation

If you use the fusion module, please cite:

> Awuah, K.T., Aplin, P., Powell, I., Smit, I.P.J. (2024). Testing the Fusion of Sentinel-2 and Planet-NICFI Mosaics for Land Cover Classification in a Heterogeneous African Savannah. *Preprints*. https://doi.org/10.20944/preprints202412.2420.v1

## License

MIT
