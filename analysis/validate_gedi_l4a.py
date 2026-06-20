#!/usr/bin/env python3
"""
analysis/validate_gedi_l4a.py
=============================
Validate the pipeline's biomass layer (CHMv2 height -> Chave per-pixel AGB) against
GEDI L4A Aboveground Biomass Density (Mg/ha), fetched from GEE per-AOI.

Method: build a georeferenced AGB mosaic (CHMv2 -> forest class -> Chave AGB per
patch), aggregate to each GEDI 25 m cell as the mean AGB density, and regress
against the co-located GEDI L4A AGBD. Reuses the GLAD validation machinery.

IMPORTANT (honest): the per-pixel tree-allometry AGB is a heuristic proxy, not a
stand-level biomass model; this script quantifies how far it sits from the GEDI
L4A reference (which is itself a lidar-driven model, not ground truth, and sparse
over steep terrain). The result motivates an area-based, GEDI-calibrated model.

Usage:
  python analysis/validate_gedi_l4a.py            # auto-fetch GEDI L4A from GEE
  python analysis/validate_gedi_l4a.py --n 50     # subset
  python analysis/validate_gedi_l4a.py --gedi path/to/agbd.tif   # local raster
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.merge import merge as rio_merge
from rasterio.transform import from_bounds
from rasterio.windows import from_bounds as window_from_bounds
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline.model import load_model_and_processor
from pipeline.tiling import Patch
from pipeline.inference import run_inference
from pipeline.carbon import classify_forest, calculate_carbon
from run import match_patches, load_config
from analysis.validate_glad import aggregate_to_grid, metrics, aoi_bounds
from scripts.fetch_gedi_l4a_gee import fetch_gedi_l4a, gedi_cache_path


def build_agb_mosaic(pairs, model, processor, device, cfg):
    """Per patch: CHMv2 -> elevation forest class -> Chave AGB; merge to one mosaic."""
    zones = cfg.get("altitude_zones", [])
    csv = str(ROOT / cfg["allometry"]["csv_path"])
    cfrac = cfg["allometry"].get("carbon_fraction", 0.47)
    datasets, mem = [], []
    for i, (esri, dem) in enumerate(pairs):
        rgb = np.array(Image.open(esri).convert("RGB"), np.uint8)
        with rasterio.open(dem) as s:
            d = s.read(1).astype(np.float32); b, crs = s.bounds, s.crs
        if crs is None:
            continue
        if d.shape != (512, 512):
            from scipy.ndimage import zoom as zm
            d = zm(d, (512 / d.shape[0], 512 / d.shape[1]), order=1).astype(np.float32)
        chm = np.clip(run_inference([Patch(rgb, i, esri.stem)], model, processor, device, cfg)[0]
                      .astype(np.float32), 0, None)
        agb = calculate_carbon(chm, classify_forest(d, zones), csv, cfrac)["agb"].astype(np.float32)
        tr = from_bounds(b.left, b.bottom, b.right, b.top, 512, 512)
        mf = MemoryFile(); mem.append(mf)
        ds = mf.open(driver="GTiff", height=512, width=512, count=1, dtype="float32",
                     crs="EPSG:4326", transform=tr, nodata=0.0)
        ds.write(agb, 1); datasets.append(ds)
        if (i + 1) % 25 == 0:
            print(f"[gedi] AGB {i+1}/{len(pairs)}")
    mosaic, m_tr = rio_merge(datasets, nodata=0.0)
    for ds in datasets:
        ds.close()
    return mosaic[0].astype(np.float32), m_tr


def run(a):
    cfg = load_config(str(ROOT / "config.yaml"))
    pairs = match_patches(ROOT / "data/input/esri_patches", ROOT / "data/input/dem_patches")
    if a.n:
        pairs = pairs[: a.n]
    left, bottom, right, top = aoi_bounds(pairs)
    bbox = (left, bottom, right, top)
    print(f"[gedi] {len(pairs)} patches | AOI {left:.4f},{bottom:.4f},{right:.4f},{top:.4f}")

    # resolve GEDI L4A reference (fail-fast before inference)
    if a.gedi:
        gpath = Path(a.gedi)
    else:
        v = cfg.get("validation") or {}
        gpath = ROOT / gedi_cache_path(bbox)
        if not gpath.exists():
            if a.no_fetch:
                sys.exit(f"[gedi] no cached GEDI L4A and --no-fetch: {gpath}")
            project = v.get("ee_project") or os.environ.get("EE_PROJECT")
            if not project:
                sys.exit("[gedi] set validation.ee_project in config.yaml (or EE_PROJECT)")
            gpath = fetch_gedi_l4a(bbox, project, out_path=gpath)
    if gpath is None or not Path(gpath).exists():
        sys.exit("[gedi] reference unavailable; aborting before inference.")

    model, processor, device = load_model_and_processor(cfg)
    agb, m_tr = build_agb_mosaic(pairs, model, processor, device, cfg)
    print(f"[gedi] AGB mosaic {agb.shape}")

    with rasterio.open(gpath) as g:
        win = window_from_bounds(left, bottom, right, top, g.transform)
        gedi = g.read(1, window=win).astype(np.float32)
        gtr = g.window_transform(win)
    gedi[~np.isfinite(gedi)] = np.nan
    ny, nx = gedi.shape
    ag = aggregate_to_grid(agb, m_tr, gtr, ny, nx)          # 'mean' = our AGB density per cell
    ours = ag["mean"]

    mask = (gedi > 0) & np.isfinite(gedi) & ~np.isnan(ours)
    if int(mask.sum()) < 10:
        sys.exit(f"[gedi] too few overlapping GEDI cells ({int(mask.sum())}); try a larger AOI.")
    met = metrics(gedi, ours, mask)                          # ref=GEDI, pred=ours
    mg, mo = float(gedi[mask].mean()), float(ours[mask].mean())
    met.update(mean_gedi=round(mg, 1), mean_ours=round(mo, 1),
               ratio_ours_over_gedi=round(mo / mg, 3))
    print("[gedi] CHMv2-AGB proxy vs GEDI L4A AGBD:", met)

    resdir = ROOT / "analysis/results"; resdir.mkdir(parents=True, exist_ok=True)
    (resdir / "gedi_l4a_validation.json").write_text(json.dumps(
        {"reference": "GEDI L4A AGBD (GEDI04_A_002_MONTHLY)", "n_patches": len(pairs),
         "aoi_bounds": [left, bottom, right, top], "metrics": met}, indent=2))
    _plot(gedi, ours, mask, met, ROOT / "paper/figures/fig9_gedi_l4a_validation.png")
    print("[gedi] wrote metrics + figure")


def _plot(gedi, ours, mask, met, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    x, y = gedi[mask], ours[mask]
    ax[0].scatter(x, y, s=6, alpha=0.3, color="#31a354")
    lim = [0, max(float(x.max()), float(y.max())) + 10]
    ax[0].plot(lim, lim, "k--", lw=1, label="1:1")
    ax[0].plot(lim, [met["slope"]*lim[0]+met["intercept"], met["slope"]*lim[1]+met["intercept"]],
               "r-", lw=1.2, label="OLS")
    ax[0].text(0.04, 0.96, f"n={met['n']}\nR²={met['r2']}\nRMSE={met['rmse']} Mg/ha\n"
               f"bias={met['bias']} Mg/ha\nours/GEDI={met['ratio_ours_over_gedi']}",
               transform=ax[0].transAxes, va="top", fontsize=8.5,
               bbox=dict(boxstyle="round", fc="white", alpha=0.8))
    ax[0].set_xlabel("GEDI L4A AGBD (Mg/ha)"); ax[0].set_ylabel("CHMv2-proxy AGB (Mg/ha)")
    ax[0].set_title("AGB: CHMv2 proxy vs GEDI L4A"); ax[0].legend(fontsize=8)
    vmax = max(float(np.nanmax(gedi[mask])), 1.0)
    for a_, d, t in [(ax[1], np.where(mask, gedi, np.nan), "GEDI L4A AGBD (Mg/ha)"),
                     (ax[2], np.where(mask, ours, np.nan), "CHMv2 proxy AGB (Mg/ha)")]:
        im = a_.imshow(d, cmap="YlGn", vmin=0, vmax=vmax); a_.set_title(t); a_.axis("off")
        plt.colorbar(im, ax=a_, fraction=0.046, pad=0.04)
    fig.suptitle("Biomass validation vs GEDI L4A (sparse spaceborne-lidar footprints; model-vs-model)",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gedi", help="explicit GEDI L4A AGBD GeoTIFF (default: auto from GEE)")
    p.add_argument("--n", type=int, default=0, help="limit patches (0 = all)")
    p.add_argument("--no-fetch", action="store_true")
    run(p.parse_args())
