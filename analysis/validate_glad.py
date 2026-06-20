#!/usr/bin/env python3
"""
analysis/validate_glad.py
=========================
Validate CHMv2 canopy heights against the GLAD "Global Forest Canopy Height,
2019" 30 m raster (Potapov et al. 2021, RSE 253:112165).

This is an INTER-COMPARISON against another *model* product (GLAD is a Landsat
regression-tree calibrated to GEDI RH95), not ground truth. GLAD's own error is
RMSE 6.6 m vs GEDI / 9.07 m vs airborne lidar, and it saturates >30 m — so it
bounds how good agreement can look. Report it as corroboration.

Method
------
1. Run CHMv2 per matched ESRI/DEM patch (model loaded once); georeference each
   chm from the DEM tile's EPSG:4326 bounds.
2. Mosaic the per-patch chm into one fine raster over the AOI.
3. Aggregate the fine chm to the GLAD 30 m grid per cell:
     - mean  : mean canopy height of vegetated (H>0) pixels in the cell
     - p95   : 95th percentile in the cell — matches GLAD's RH95 "top height"
4. Pair valid cells (GLAD 1-60 m; chm present) and compute n, bias, RMSE, MAE,
   Pearson r, R^2, and the OLS slope/intercept. Plot scatter + maps.

GLAD raster: download the tile/mosaic covering your AOI from
https://glad.umd.edu/dataset/gedi/ (data served from gladxfer.umd.edu) and pass
its path with --glad. Pixel values 1-60 = height (m); >60 are water/no-data
codes (confirm against the product legend) and are masked.

Usage
-----
  python analysis/validate_glad.py --glad /path/to/Forest_height_2019.tif
  python analysis/validate_glad.py --glad ... --n 50      # subset (testing)
  python analysis/validate_glad.py --selftest --n 6       # code path, no GLAD
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.io import MemoryFile
from rasterio.merge import merge as rio_merge
from rasterio.transform import from_bounds, Affine
from rasterio.windows import from_bounds as window_from_bounds
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline.model import load_model_and_processor
from pipeline.tiling import Patch
from pipeline.inference import run_inference
from run import match_patches, load_config
from scripts.fetch_glad_gee import fetch_glad, glad_cache_path, GLAD_ASSET_DEFAULT

GLAD_RES_DEG = 0.00025          # GLAD GFCH 2019 native pixel size (~30 m)
GLAD_MAX_VALID_M = 60           # values 1-60 = height (m); >60 = water/no-data codes


def resolve_glad(cfg, bbox, no_fetch=False):
    """Return a local GLAD raster for THIS AOI: cached file if present, else
    auto-fetch from GEE (config validation.ee_project / env EE_PROJECT)."""
    v = (cfg.get("validation") or {})
    path = ROOT / glad_cache_path(bbox, v.get("cache_dir", "data/input/glad"))
    if path.exists():
        print(f"[glad] cached reference for AOI: {path}")
        return path
    if no_fetch:
        sys.exit(f"[glad] no cached GLAD for this AOI and --no-fetch set:\n  {path}")
    project = v.get("ee_project") or os.environ.get("EE_PROJECT")
    if not project:
        sys.exit("[glad] auto-fetch needs an Earth Engine project: set validation.ee_project "
                 "in config.yaml or export EE_PROJECT=<id>")
    print(f"[glad] auto-fetching GLAD from GEE for AOI bbox {tuple(round(c,4) for c in bbox)}")
    return fetch_glad(bbox, project, out_path=path,
                      asset=v.get("glad_asset", GLAD_ASSET_DEFAULT),
                      scale=v.get("glad_scale_m"))


# ── build a georeferenced fine CHMv2 mosaic over the AOI ──────────────────────
def build_chm_mosaic(pairs, model, processor, device, cfg):
    datasets, mem = [], []
    for i, (esri_path, dem_path) in enumerate(pairs):
        esri = np.array(Image.open(esri_path).convert("RGB"), dtype=np.uint8)
        with rasterio.open(dem_path) as s:
            b, crs = s.bounds, s.crs
        if crs is None:
            continue
        chm = run_inference([Patch(esri, i, esri_path.stem)], model, processor, device, cfg)[0]
        chm = np.clip(chm.astype(np.float32), 0, None)
        tr = from_bounds(b.left, b.bottom, b.right, b.top, chm.shape[1], chm.shape[0])
        mf = MemoryFile(); mem.append(mf)
        ds = mf.open(driver="GTiff", height=chm.shape[0], width=chm.shape[1], count=1,
                     dtype="float32", crs="EPSG:4326", transform=tr, nodata=0.0)
        ds.write(chm, 1)
        datasets.append(ds)
        if (i + 1) % 25 == 0:
            print(f"[glad] inferred {i+1}/{len(pairs)} patches")
    if not datasets:
        raise RuntimeError("No georeferenced patches; check DEM CRS.")
    mosaic, m_tr = rio_merge(datasets, nodata=0.0)
    for ds in datasets:
        ds.close()
    return mosaic[0].astype(np.float32), m_tr


# ── aggregate fine chm to a target 30 m grid (mean + p95 per cell) ────────────
def aggregate_to_grid(chm, m_tr, grid_tr, ny, nx):
    H, W = chm.shape
    lon = m_tr.c + (np.arange(W) + 0.5) * m_tr.a
    lat = m_tr.f + (np.arange(H) + 0.5) * m_tr.e
    gc = np.floor((lon - grid_tr.c) / grid_tr.a).astype(np.int64)   # col per source column
    gr = np.floor((lat - grid_tr.f) / grid_tr.e).astype(np.int64)   # row per source row
    GR = np.repeat(gr, W)
    GC = np.tile(gc, H)
    CH = chm.ravel()
    m = (CH > 0) & (GR >= 0) & (GR < ny) & (GC >= 0) & (GC < nx)
    cell = GR[m] * nx + GC[m]
    df = pd.DataFrame({"cell": cell, "h": CH[m]})
    agg = df.groupby("cell")["h"].agg(mean="mean", p95=lambda s: np.percentile(s, 95), n="count")
    out = {k: np.full(ny * nx, np.nan, np.float32) for k in ("mean", "p95", "n")}
    for k in out:
        out[k][agg.index.values] = agg[k].values
    return {k: v.reshape(ny, nx) for k, v in out.items()}


def metrics(ref, pred, mask):
    x, y = ref[mask].astype(float), pred[mask].astype(float)
    d = y - x
    sl, ic = np.polyfit(x, y, 1)
    return dict(n=int(x.size), bias=round(float(d.mean()), 3),
                rmse=round(float(np.sqrt((d ** 2).mean())), 3),
                mae=round(float(np.abs(d).mean()), 3),
                pearson_r=round(float(np.corrcoef(x, y)[0, 1]), 3),
                r2=round(float(np.corrcoef(x, y)[0, 1] ** 2), 3),
                slope=round(float(sl), 3), intercept=round(float(ic), 3))


def aoi_bounds(pairs):
    xs0 = xs1 = ys0 = ys1 = None
    for _, dem_path in pairs:
        with rasterio.open(dem_path) as s:
            b = s.bounds
        xs0 = b.left if xs0 is None else min(xs0, b.left)
        ys0 = b.bottom if ys0 is None else min(ys0, b.bottom)
        xs1 = b.right if xs1 is None else max(xs1, b.right)
        ys1 = b.top if ys1 is None else max(ys1, b.top)
    return xs0, ys0, xs1, ys1


def run(args):
    cfg = load_config(str(ROOT / "config.yaml"))
    pairs = match_patches(ROOT / "data/input/esri_patches", ROOT / "data/input/dem_patches")
    if args.n:
        pairs = pairs[: args.n]
    left, bottom, right, top = aoi_bounds(pairs)
    print(f"[glad] {len(pairs)} patches | AOI {left:.4f},{bottom:.4f},{right:.4f},{top:.4f}")

    # Resolve the GLAD reference for THIS AOI BEFORE inference (fail fast):
    # --glad override, else per-bbox cache, else auto-fetch from GEE.
    glad_path = None
    if not args.selftest:
        glad_path = Path(args.glad) if args.glad else resolve_glad(
            cfg, (left, bottom, right, top), no_fetch=args.no_fetch)
        if glad_path is None or not Path(glad_path).exists():
            sys.exit("[glad] reference raster unavailable for AOI (Drive export pending?); "
                     "aborting before inference.")

    model, processor, device = load_model_and_processor(cfg)
    chm, m_tr = build_chm_mosaic(pairs, model, processor, device, cfg)
    print(f"[glad] mosaic {chm.shape}")

    figdir = ROOT / "paper/figures"; figdir.mkdir(parents=True, exist_ok=True)
    resdir = ROOT / "analysis/results"; resdir.mkdir(parents=True, exist_ok=True)

    if args.selftest:
        # Build a GLAD-like 30 m grid over the AOI and aggregate — proves the
        # mosaic+aggregation+metrics code path WITHOUT any GLAD comparison.
        nx = int(np.ceil((right - left) / GLAD_RES_DEG))
        ny = int(np.ceil((top - bottom) / GLAD_RES_DEG))
        grid_tr = Affine(GLAD_RES_DEG, 0, left, 0, -GLAD_RES_DEG, top)
        ag = aggregate_to_grid(chm, m_tr, grid_tr, ny, nx)
        valid = ~np.isnan(ag["mean"])
        print(f"[selftest] {ny}x{nx} grid, {valid.sum()} cells with data")
        print(f"[selftest] CHMv2 cell-mean: {np.nanmean(ag['mean']):.2f} m | "
              f"cell-p95: {np.nanmean(ag['p95']):.2f} m")
        print(f"[selftest] metric-code sanity (mean vs mean): "
              f"{metrics(ag['mean'], ag['mean'], valid)}")
        print("[selftest] OK — supply --glad <tif> for the real comparison.")
        return

    with rasterio.open(glad_path) as g:
        win = window_from_bounds(left, bottom, right, top, g.transform)
        glad = g.read(1, window=win).astype(np.float32)
        grid_tr = g.window_transform(win)
    ny, nx = glad.shape
    ag = aggregate_to_grid(chm, m_tr, grid_tr, ny, nx)

    glad_valid = (glad >= 1) & (glad <= GLAD_MAX_VALID_M)
    out = {}
    for key in ("mean", "p95"):
        mask = glad_valid & ~np.isnan(ag[key])
        if mask.sum() < 10:
            print(f"[glad] too few overlapping cells for '{key}' ({int(mask.sum())})"); continue
        out[key] = metrics(glad, ag[key], mask)
        print(f"[glad] CHMv2 {key} vs GLAD: {out[key]}")

    (resdir / "glad_validation.json").write_text(json.dumps(
        {"reference": "GLAD GFCH 2019 (Potapov 2021)", "n_patches": len(pairs),
         "aoi_bounds": [left, bottom, right, top], "metrics": out}, indent=2))
    _plot(glad, ag, glad_valid, out, figdir / "fig8_glad_validation.png")
    print(f"[glad] wrote metrics → {resdir/'glad_validation.json'} and figure")


def _plot(glad, ag, glad_valid, out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    m = glad_valid & ~np.isnan(ag["p95"])
    x, y = glad[m], ag["p95"][m]
    ax[0].scatter(x, y, s=6, alpha=0.3, color="#2c7fb8")
    lim = [0, max(float(x.max()), float(y.max())) + 2]
    ax[0].plot(lim, lim, "k--", lw=1, label="1:1")
    if "p95" in out:
        s, i = out["p95"]["slope"], out["p95"]["intercept"]
        ax[0].plot(lim, [s * lim[0] + i, s * lim[1] + i], "r-", lw=1.2, label="OLS fit")
        ax[0].text(0.04, 0.96, f"n={out['p95']['n']}\nR²={out['p95']['r2']}\n"
                   f"RMSE={out['p95']['rmse']} m\nbias={out['p95']['bias']} m",
                   transform=ax[0].transAxes, va="top", fontsize=9,
                   bbox=dict(boxstyle="round", fc="white", alpha=0.8))
    ax[0].set_xlabel("GLAD 2019 height (m)"); ax[0].set_ylabel("CHMv2 cell p95 (m)")
    ax[0].set_title("CHMv2 vs GLAD (30 m cells)"); ax[0].legend(fontsize=8)
    for a, d, t in [(ax[1], np.where(glad_valid, glad, np.nan), "GLAD 2019 (m)"),
                    (ax[2], ag["p95"], "CHMv2 p95 → 30 m (m)")]:
        im = a.imshow(d, cmap="viridis", vmin=0, vmax=30); a.set_title(t); a.axis("off")
        plt.colorbar(im, ax=a, fraction=0.046, pad=0.04)
    fig.suptitle("Inter-comparison vs GLAD/GEDI 2019 (model-vs-model; GLAD RMSE 6.6–9 m, saturates >30 m)",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--glad", help="explicit GLAD GeoTIFF path (default: auto per-AOI from GEE)")
    p.add_argument("--n", type=int, default=0, help="limit patches (0 = all)")
    p.add_argument("--no-fetch", action="store_true", help="never call GEE; require a cached/--glad raster")
    p.add_argument("--selftest", action="store_true", help="run code path without GLAD")
    run(p.parse_args())
