#!/usr/bin/env python3
"""
analysis/calibrate_agbd_gedi.py
===============================
Replace the per-pixel Chave proxy with a VALIDATED, area-based biomass model
calibrated against GEDI L4A AGBD — the defensible remote-sensing approach.

Pipeline:
  1. Build a georeferenced CHMv2 canopy-height mosaic over the AOI.
  2. For each GEDI 25 m cell, compute area-based height metrics (mean, std, max,
     percentiles p50/p75/p90/p95, canopy cover ≥2 m and ≥5 m) from the fine
     CHMv2 pixels inside it  ->  the FEATURES.
  3. Pair with GEDI L4A AGBD (Mg/ha) in that cell  ->  the TARGET.
  4. Train/test split; fit (a) an interpretable power law AGBD = a·p95^b and
     (b) a Random Forest on all features; report HELD-OUT R²/RMSE/MAE.
  5. Apply the model to every covered cell  ->  a calibrated AGBD map; save the
     model, metrics and a figure.

Honesty notes:
  * GEDI L4A is itself a lidar-driven model (not ground truth) and sparse over
    steep terrain; treat this as calibration to the best available reference.
  * A random train/test split is optimistic under spatial autocorrelation; use
    --spatial for a blocked split (recommended for the paper's headline number).

Run AFTER the GEDI L4A raster is cached (validate_gedi_l4a.py does this) or it
auto-fetches. Rebuilds the CHMv2 mosaic each run (~8 min, 210 patches).

Usage:
  python analysis/calibrate_agbd_gedi.py                 # all patches, random split
  python analysis/calibrate_agbd_gedi.py --spatial       # blocked spatial split
  python analysis/calibrate_agbd_gedi.py --n 60          # subset (quick test)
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
from rasterio.windows import from_bounds as window_from_bounds

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from run import match_patches, load_config
from pipeline.model import load_model_and_processor
from analysis.validate_glad import build_chm_mosaic, aoi_bounds
from scripts.fetch_gedi_l4a_gee import fetch_gedi_l4a, gedi_cache_path

FEATURES = ["hmean", "hstd", "hmax", "hp50", "hp75", "hp90", "hp95", "cover2", "cover5"]
MIN_FINE_PX = 200          # min fine CHMv2 pixels per 25 m cell to trust its metrics


def cell_features(chm, m_tr, grid_tr, ny, nx):
    """Area-based canopy-height metrics per reference-grid cell (incl. gaps)."""
    H, W = chm.shape
    lon = m_tr.c + (np.arange(W) + 0.5) * m_tr.a
    lat = m_tr.f + (np.arange(H) + 0.5) * m_tr.e
    gc = np.floor((lon - grid_tr.c) / grid_tr.a).astype(np.int64)
    gr = np.floor((lat - grid_tr.f) / grid_tr.e).astype(np.int64)
    GR = np.repeat(gr, W); GC = np.tile(gc, H); CH = np.clip(chm.ravel(), 0, None)
    m = (GR >= 0) & (GR < ny) & (GC >= 0) & (GC < nx)
    df = pd.DataFrame({"cell": GR[m] * nx + GC[m], "h": CH[m]})
    g = df.groupby("cell")["h"]
    feat = g.agg(
        hmean="mean", hstd="std", hmax="max",
        hp50=lambda s: np.percentile(s, 50),
        hp75=lambda s: np.percentile(s, 75),
        hp90=lambda s: np.percentile(s, 90),
        hp95=lambda s: np.percentile(s, 95),
        cover2=lambda s: float((s >= 2).mean()),
        cover5=lambda s: float((s >= 5).mean()),
        npx="count",
    )
    return feat[feat["npx"] >= MIN_FINE_PX].copy()


def evaluate(y_true, y_pred):
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    e = y_pred - y_true
    return dict(n=int(len(y_true)),
                r2=round(float(r2_score(y_true, y_pred)), 3),
                rmse=round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
                mae=round(float(mean_absolute_error(y_true, y_pred)), 2),
                bias=round(float(e.mean()), 2))


def run(a):
    from sklearn.ensemble import RandomForestRegressor
    import joblib

    cfg = load_config(str(ROOT / "config.yaml"))
    pairs = match_patches(ROOT / "data/input/esri_patches", ROOT / "data/input/dem_patches")
    if a.n:
        pairs = pairs[: a.n]
    left, bottom, right, top = aoi_bounds(pairs)
    bbox = (left, bottom, right, top)
    print(f"[cal] {len(pairs)} patches | AOI {left:.4f},{bottom:.4f},{right:.4f},{top:.4f}")

    # GEDI L4A reference (cache or auto-fetch) — resolve before inference
    gpath = ROOT / gedi_cache_path(bbox)
    if not gpath.exists():
        v = cfg.get("validation") or {}
        project = v.get("ee_project") or os.environ.get("EE_PROJECT")
        if not project:
            sys.exit("[cal] set validation.ee_project in config.yaml (or EE_PROJECT)")
        gpath = fetch_gedi_l4a(bbox, project, out_path=gpath)

    # CHMv2 height mosaic
    model, processor, device = load_model_and_processor(cfg)
    chm, m_tr = build_chm_mosaic(pairs, model, processor, device, cfg)
    print(f"[cal] CHMv2 mosaic {chm.shape}")

    # GEDI grid + target
    with rasterio.open(gpath) as g:
        win = window_from_bounds(left, bottom, right, top, g.transform)
        gedi = g.read(1, window=win).astype(np.float32)
        gtr = g.window_transform(win)
    gedi[~np.isfinite(gedi)] = np.nan
    ny, nx = gedi.shape

    feat = cell_features(chm, m_tr, gtr, ny, nx)
    tgt = gedi.ravel()
    feat["agbd"] = tgt[feat.index.values]
    feat["row"] = (feat.index.values // nx)
    feat["col"] = (feat.index.values % nx)
    data = feat[(feat["agbd"] > 0) & np.isfinite(feat["agbd"])].copy()
    print(f"[cal] {len(data)} cells with CHMv2 features AND GEDI AGBD")
    if len(data) < 50:
        sys.exit(f"[cal] too few paired cells ({len(data)}); use a larger AOI.")

    X = data[FEATURES].fillna(0.0).values
    y = data["agbd"].values

    # train/test split — random or spatial-block (held-out columns)
    if a.spatial:
        band = (data["col"].values // 8) % 5                     # 5 spatial bands
        test = band == 0                                         # ~20% held out spatially
        tag = "spatial-block"
    else:
        from sklearn.model_selection import train_test_split
        idx = np.arange(len(y))
        tr, te = train_test_split(idx, test_size=0.3, random_state=42)
        test = np.zeros(len(y), bool); test[te] = True
        tag = "random-70/30"
    train = ~test
    print(f"[cal] split={tag} | train {int(train.sum())} test {int(test.sum())}")

    results = {"split": tag, "n_cells": int(len(data)), "features": FEATURES,
               "mean_gedi_agbd": round(float(y.mean()), 1)}

    # (a) interpretable power law: AGBD = a * p95^b   (log-log OLS on training)
    p95 = data["hp95"].values
    ok = (p95 > 0.5) & (y > 0)
    b, loga = np.polyfit(np.log(p95[ok & train]), np.log(y[ok & train]), 1)
    a_coef = float(np.exp(loga))
    pl_pred = a_coef * np.power(np.clip(data["hp95"].values, 1e-3, None), b)
    results["power_law"] = {"form": "AGBD = a * p95^b", "a": round(a_coef, 3), "b": round(float(b), 3),
                            "test": evaluate(y[test], pl_pred[test])}
    print(f"[cal] power law AGBD={a_coef:.2f}*p95^{b:.2f}  test={results['power_law']['test']}")

    # (b) Random Forest on all features
    rf = RandomForestRegressor(n_estimators=400, max_depth=None, min_samples_leaf=3,
                               random_state=42, n_jobs=-1)
    rf.fit(X[train], y[train])
    rf_pred = rf.predict(X)
    results["random_forest"] = {
        "test": evaluate(y[test], rf_pred[test]),
        "importances": {f: round(float(i), 3) for f, i in zip(FEATURES, rf.feature_importances_)},
    }
    print(f"[cal] random forest  test={results['random_forest']['test']}")

    # apply RF to ALL covered cells -> calibrated AGBD map + landscape carbon
    all_feat = cell_features(chm, m_tr, gtr, ny, nx)
    pred_all = rf.predict(all_feat[FEATURES].fillna(0.0).values)
    agbd_map = np.full((ny, nx), np.nan, np.float32)
    agbd_map[all_feat.index.values // nx, all_feat.index.values % nx] = pred_all
    # cell area (ha) from grid transform
    import math
    latm = (bottom + top) / 2
    cell_ha = (abs(gtr.a) * 111_320 * math.cos(math.radians(latm)) * abs(gtr.e) * 110_540) / 1e4
    carbon_total = float(np.nansum(agbd_map) * 0.47 * cell_ha)
    results["calibrated_landscape"] = {
        "mean_agbd_mgha": round(float(np.nanmean(agbd_map)), 1),
        "cell_area_ha": round(cell_ha, 4),
        "carbon_total_mgc": round(carbon_total, 1),
        "note": "carbon = AGBD * 0.47 (IPCC) over covered cells",
    }

    # save model, raster, metrics, figure
    resdir = ROOT / "analysis/results"; resdir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": rf, "features": FEATURES}, resdir / "agbd_model.joblib")
    with rasterio.open(resdir / "agbd_calibrated.tif", "w", driver="GTiff", height=ny, width=nx,
                       count=1, dtype="float32", crs="EPSG:4326", transform=gtr, nodata=np.nan) as dst:
        dst.write(agbd_map, 1)
    (resdir / "agbd_model_metrics.json").write_text(json.dumps(results, indent=2))
    _plot(y, rf_pred, test, rf, agbd_map, gedi, results, ROOT / "paper/figures/fig10_agbd_calibration.png")
    print("[cal] wrote agbd_model.joblib, agbd_calibrated.tif, agbd_model_metrics.json, fig10")
    print(json.dumps(results, indent=2))


def _plot(y, rf_pred, test, rf, agbd_map, gedi, results, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    xt, yt = y[test], rf_pred[test]
    ax[0].scatter(xt, yt, s=8, alpha=0.4, color="#2c7fb8")
    lim = [0, max(float(xt.max()), float(yt.max())) + 10]
    ax[0].plot(lim, lim, "k--", lw=1, label="1:1")
    m = results["random_forest"]["test"]
    ax[0].text(0.04, 0.96, f"held-out ({results['split']})\nn={m['n']}\nR²={m['r2']}\n"
               f"RMSE={m['rmse']} Mg/ha\nbias={m['bias']}", transform=ax[0].transAxes, va="top",
               fontsize=8.5, bbox=dict(boxstyle="round", fc="white", alpha=0.8))
    ax[0].set_xlabel("GEDI L4A AGBD (Mg/ha)"); ax[0].set_ylabel("Calibrated model (Mg/ha)")
    ax[0].set_title("Validated AGBD: model vs GEDI L4A"); ax[0].legend(fontsize=8)
    imp = results["random_forest"]["importances"]
    ax[1].barh(list(imp.keys()), list(imp.values()), color="#31a354")
    ax[1].set_title("RF feature importance"); ax[1].invert_yaxis()
    im = ax[2].imshow(agbd_map, cmap="YlGn", vmin=0, vmax=float(np.nanpercentile(gedi, 95)))
    ax[2].set_title("Calibrated AGBD map (Mg/ha)"); ax[2].axis("off")
    plt.colorbar(im, ax=ax[2], fraction=0.046, pad=0.04)
    fig.suptitle("GEDI L4A-calibrated area-based biomass model", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=0, help="limit patches (0 = all)")
    p.add_argument("--spatial", action="store_true", help="blocked spatial split (honest CV)")
    run(p.parse_args())
