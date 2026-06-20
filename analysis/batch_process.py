#!/usr/bin/env python3
"""
analysis/batch_process.py
=========================
Run the full carbon-accounting pipeline over every matched ESRI/DEM patch and
record REAL per-patch statistics for the paper. Two corrections vs. run.py:

  1. Pixel ground area is read from each DEM tile's own georeferencing
     (EPSG:4326 bounds) instead of the hard-coded 4 m^2/px in patch_stats().
     At zoom 18, lat ~30.45 deg, the true pixel is ~0.515 x 0.511 m
     (~0.263 m^2), so the old code overstated area/totals by ~15x.

  2. Per-patch centroid (lon, lat) is stored so figures can be placed in space.

Outputs (under analysis/results/):
  patch_stats.csv     one row per patch (real, georeferenced statistics)
  pixel_sample.npz    pooled per-pixel sample (chm, dem, agb, carbon, class)
  run_summary.json    study-area aggregate totals
"""
from __future__ import annotations
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.model import load_model_and_processor
from pipeline.tiling import Patch
from pipeline.inference import run_inference
from pipeline.carbon import classify_forest, calculate_carbon, CLASS_NAMES
from run import match_patches, load_config

SAMPLE_PER_PATCH = 1500          # forested pixels sampled per patch for pooled histograms
CANOPY_MIN_M = 1.0               # pixels with CHM >= this count as "treed" for cover stats
RNG = np.random.default_rng(42)


def pixel_area_m2(bounds, width, height) -> tuple[float, float, float, float]:
    """Return (px_area_m2, ground_w_m, ground_h_m, lat_mid) from EPSG:4326 bounds."""
    lat_mid = (bounds.bottom + bounds.top) / 2.0
    gw = (bounds.right - bounds.left) * 111_320.0 * math.cos(math.radians(lat_mid))
    gh = (bounds.top - bounds.bottom) * 110_540.0
    return (gw / width) * (gh / height), gw, gh, lat_mid


def main():
    cfg = load_config(str(ROOT / "config.yaml"))
    esri_dir = ROOT / "data/input/esri_patches"
    dem_dir = ROOT / "data/input/dem_patches"
    out_dir = ROOT / "analysis/results"
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = match_patches(esri_dir, dem_dir)
    print(f"[batch] {len(pairs)} matched ESRI/DEM pairs")

    model, processor, device = load_model_and_processor(cfg)
    zones = cfg.get("altitude_zones", [])
    allometry_csv = str(ROOT / cfg["allometry"]["csv_path"])
    cfrac = cfg["allometry"].get("carbon_fraction", 0.47)

    rows = []
    samp = {k: [] for k in ("chm", "dem", "agb", "carbon", "cls")}

    for idx, (esri_path, dem_path) in enumerate(pairs):
        esri_rgb = np.array(Image.open(esri_path).convert("RGB"), dtype=np.uint8)
        with rasterio.open(dem_path) as src:
            dem = src.read(1).astype(np.float32)
            bounds = src.bounds
            W, H = src.width, src.height
        if dem.shape != (512, 512):
            from scipy.ndimage import zoom as ndzoom
            dem = ndzoom(dem, (512 / dem.shape[0], 512 / dem.shape[1]), order=1).astype(np.float32)

        px_m2, gw, gh, lat_mid = pixel_area_m2(bounds, 512, 512)
        px_ha = px_m2 / 10_000.0
        lon_mid = (bounds.left + bounds.right) / 2.0

        patch = Patch(array=esri_rgb, patch_idx=idx, name=esri_path.stem)
        chm = run_inference([patch], model, processor, device, cfg)[0].astype(np.float32)
        chm = np.clip(chm, 0, None)
        fclass = classify_forest(dem, zones)
        res = calculate_carbon(chm, fclass, allometry_csv, cfrac)
        agb, carbon = res["agb"], res["carbon_density"]

        treed = chm >= CANOPY_MIN_M          # canopy-cover threshold
        veg = chm > 0                         # vegetated pixels (sampled population)
        n_treed = int(treed.sum())
        valid_chm = chm[veg]
        cls_frac = {CLASS_NAMES[c]: float((fclass == c).mean()) for c in CLASS_NAMES}

        row = dict(
            patch=esri_path.stem, idx=idx, lon=round(lon_mid, 6), lat=round(lat_mid, 6),
            px_m2=round(px_m2, 4), patch_area_ha=round(px_ha * 512 * 512, 4),
            chm_mean_m=round(float(valid_chm.mean()), 3) if valid_chm.size else 0.0,
            chm_p95_m=round(float(np.percentile(valid_chm, 95)), 3) if valid_chm.size else 0.0,
            chm_max_m=round(float(valid_chm.max()), 3) if valid_chm.size else 0.0,
            canopy_cover_pct=round(100.0 * n_treed / chm.size, 2),
            dem_mean_m=round(float(dem.mean()), 1),
            dem_min_m=round(float(dem.min()), 1), dem_max_m=round(float(dem.max()), 1),
            agb_mean_mgha=round(float(agb[agb > 0].mean()), 3) if np.any(agb > 0) else 0.0,
            carbon_mean_mgcha=round(float(carbon[carbon > 0].mean()), 3) if np.any(carbon > 0) else 0.0,
            carbon_total_mgc=round(float((carbon * px_ha).sum()), 4),  # MgC over patch (corrected)
        )
        row.update({f"frac_{k}": round(v, 4) for k, v in cls_frac.items()})
        rows.append(row)

        # pooled sample of vegetated pixels (H>0) — single consistent population
        ys, xs = np.where(veg)
        if ys.size:
            take = RNG.choice(ys.size, size=min(SAMPLE_PER_PATCH, ys.size), replace=False)
            yy, xx = ys[take], xs[take]
            samp["chm"].append(chm[yy, xx]); samp["dem"].append(dem[yy, xx])
            samp["agb"].append(agb[yy, xx]); samp["carbon"].append(carbon[yy, xx])
            samp["cls"].append(fclass[yy, xx])

        if (idx + 1) % 10 == 0 or idx == len(pairs) - 1:
            print(f"[batch] {idx+1}/{len(pairs)}  {esri_path.stem}  "
                  f"CHM={row['chm_mean_m']}m  C={row['carbon_mean_mgcha']}MgC/ha")

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "patch_stats.csv", index=False)

    pooled = {k: np.concatenate(v).astype(np.float32) for k, v in samp.items() if v}
    np.savez_compressed(out_dir / "pixel_sample.npz", **pooled)

    total_area_ha = float(df["patch_area_ha"].sum())
    total_c = float(df["carbon_total_mgc"].sum())
    summary = dict(
        n_patches=len(df),
        study_area_ha=round(total_area_ha, 3),
        mean_pixel_m2=round(float(df["px_m2"].mean()), 4),
        chm_mean_m=round(float(df["chm_mean_m"].mean()), 3),
        chm_max_m=round(float(df["chm_max_m"].max()), 3),
        canopy_cover_pct=round(float(df["canopy_cover_pct"].mean()), 2),
        agb_mean_mgha=round(float(df["agb_mean_mgha"].mean()), 3),
        carbon_mean_mgcha=round(float(df["carbon_mean_mgcha"].mean()), 3),
        carbon_total_mgc=round(total_c, 3),
        carbon_density_landscape_mgcha=round(total_c / total_area_ha, 3),
        elevation_range_m=[round(float(df["dem_min_m"].min()), 1), round(float(df["dem_max_m"].max()), 1)],
        class_fraction_mean={k: round(float(df[f"frac_{k}"].mean()), 4) for k in CLASS_NAMES.values()},
    )
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n[batch] DONE")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
