"""Fuse Sentinel-2 with Planet-NICFI and assess fusion quality.

Follows the workflow of Awuah et al. (2024), Sections 2.5-2.6:
  1. Pan-sharpen Sentinel-2 with Planet using Gram-Schmidt and PCA.
  2. Compare each fused image with the original Sentinel-2 using the per-band
     correlation coefficient (CC) and 9 x 9 moving-window SSIM.

Usage (from the repository root):

    python examples/fuse_sentinel2_planet.py
    python examples/fuse_sentinel2_planet.py --ms data/input/s2.tif --pan data/input/planet.tif \
        --low-pan-bands 1 2 3 7 --out-dir data/output

Outputs written to --out-dir:
  fused_<method>.tif     fused image on the Planet grid
  ssim_<method>.tif      per-pixel SSIM, averaged over bands
  s2_on_fused_grid.tif   original Sentinel-2 resampled to the fused grid (reference for metrics)
  quality.csv            per-band CC and mean SSIM for every method
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import rasterio

from kspatial import pansharpen, quality, raster

DST_NODATA = -9999.0


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ms", default="data/input/sentinel2_10bands.tif", help="Sentinel-2 (low-res multispectral)")
    p.add_argument("--pan", default="data/input/planet_nicfi.tif", help="Planet-NICFI (high-res)")
    p.add_argument("--out-dir", default="data/output")
    p.add_argument("--methods", nargs="+", default=["gs", "pca"], choices=["gs", "pca"])
    p.add_argument("--low-pan-bands", nargs="+", type=int, default=None,
                   help="1-based Sentinel-2 bands averaged into the low-res pan (GS). Default: all bands.")
    p.add_argument("--resampling", default="bilinear", help="Kernel for upsampling Sentinel-2 (default: bilinear)")
    p.add_argument("--ms-nodata", type=float, default=None, help="Override Sentinel-2 nodata value (e.g. 0)")
    p.add_argument("--pan-nodata", type=float, default=None, help="Override Planet nodata value (e.g. 0)")
    p.add_argument("--ssim-window", type=int, default=9)
    p.add_argument("--block-size", type=int, default=1024)
    return p.parse_args()


def read_bands_first(path):
    with rasterio.open(path) as src:
        return src.read(out_dtype="float64"), src.descriptions, src.nodata


def write_single_band(path, array, ref_path):
    with rasterio.open(ref_path) as ref:
        profile = dict(driver="GTiff", width=ref.width, height=ref.height, count=1, dtype="float32",
                       crs=ref.crs, transform=ref.transform, nodata=DST_NODATA, compress="deflate")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(np.where(np.isfinite(array), array, DST_NODATA).astype("float32"), 1)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for label, path in (("Sentinel-2", args.ms), ("Planet", args.pan)):
        with rasterio.open(path) as src:
            print(f"{label:<11} {path}: {src.count} bands {src.descriptions}, {src.width}x{src.height}, "
                  f"res {src.res[0]:.3g} {src.crs.linear_units if src.crs.is_projected else 'deg'}, {src.crs}")

    # 1. Fusion
    fused_paths = {}
    for method in args.methods:
        dst = out_dir / f"fused_{method}.tif"
        t0 = time.perf_counter()
        params = pansharpen(
            args.ms, args.pan, str(dst), method=method,
            low_pan_bands=args.low_pan_bands if method == "gs" else None,
            resampling=args.resampling, ms_nodata=args.ms_nodata, pan_nodata=args.pan_nodata,
            dst_nodata=DST_NODATA, block_size=args.block_size,
        )
        print(f"\n[{method.upper()}] fused in {time.perf_counter() - t0:.1f}s -> {dst}")
        print(f"  low-pan weights: {np.round(params.weights, 3)}")
        print(f"  injection gains: {np.round(params.gains, 3)}")
        fused_paths[method] = dst

    # 2. Quality assessment against Sentinel-2 on the fused grid, using the
    #    same kernel the fusion used to upsample it.
    ref_path = out_dir / "s2_on_fused_grid.tif"
    raster.resample(str(next(iter(fused_paths.values()))), args.ms, str(ref_path), resampling=args.resampling)
    s2, band_names, s2_nodata = read_bands_first(ref_path)
    s2_valid = np.isfinite(s2).all(axis=0)
    if args.ms_nodata is not None:
        s2_valid &= ~(s2 == args.ms_nodata).any(axis=0)
    elif s2_nodata is not None:
        s2_valid &= ~(s2 == s2_nodata).any(axis=0)
    band_names = [d or f"B{i}" for i, d in enumerate(band_names, start=1)]

    rows = []
    for method, path in fused_paths.items():
        fused, _, _ = read_bands_first(path)
        valid = s2_valid & ~(fused == DST_NODATA).any(axis=0)
        fused[:, ~valid] = np.nan

        cc = quality.band_correlation(s2, fused, mask=valid)
        ssim_maps = quality.ssim(s2, fused, win_size=args.ssim_window, mask=valid, full=True)
        ssim_mean = np.nanmean(ssim_maps.reshape(len(band_names), -1), axis=1)
        write_single_band(out_dir / f"ssim_{method}.tif", np.nanmean(ssim_maps, axis=0), path)

        for name, c, s in zip(band_names, cc, ssim_mean):
            rows.append({"method": method, "band": name, "cc": round(float(c), 4), "ssim": round(float(s), 4)})

    # 3. Report
    print(f"\nQuality vs original Sentinel-2 (SSIM window {args.ssim_window}x{args.ssim_window}):")
    print(f"  {'band':<6}" + "".join(f"{m.upper() + ' CC':>10}{m.upper() + ' SSIM':>11}" for m in fused_paths))
    for name in band_names:
        line = f"  {name:<6}"
        for m in fused_paths:
            r = next(r for r in rows if r["method"] == m and r["band"] == name)
            line += f"{r['cc']:>10.3f}{r['ssim']:>11.3f}"
        print(line)
    line = f"  {'mean':<6}"
    for m in fused_paths:
        mr = [r for r in rows if r["method"] == m]
        line += f"{np.mean([r['cc'] for r in mr]):>10.3f}{np.mean([r['ssim'] for r in mr]):>11.3f}"
    print(line)

    csv_path = out_dir / "quality.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "band", "cc", "ssim"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {csv_path}")


if __name__ == "__main__":
    main()
