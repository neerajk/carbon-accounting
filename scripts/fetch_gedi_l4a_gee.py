#!/usr/bin/env python3
"""
scripts/fetch_gedi_l4a_gee.py
=============================
Acquire GEDI L4A Aboveground Biomass Density (Mg/ha) for an AOI from GEE as a
local GeoTIFF, to validate the pipeline's biomass/carbon layer.

Asset (verified by introspection): LARSE/GEDI/GEDI04_A_002_MONTHLY
  band `agbd` = AGBD (Mg/ha); quality via `l4_quality_flag`==1, `degrade_flag`==0.
GEDI is footprint-sparse (orbit tracks) — the masked monthly mosaic gives AGBD
only where quality footprints fell (over this AOI: ~1000 valid 25 m cells).
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

GEDI_L4A_ASSET = "LARSE/GEDI/GEDI04_A_002_MONTHLY"
RES_DEG = 0.00025


def gedi_cache_path(bbox, cache_dir="data/input/gedi_l4a") -> Path:
    tag = "_".join(f"{c:.4f}" for c in bbox)
    return Path(cache_dir) / f"gedi_l4a_agbd_{tag}.tif"


def fetch_gedi_l4a(bbox, project, out_path=None, scale=25.0, cache_dir="data/input/gedi_l4a"):
    out = Path(out_path) if out_path else gedi_cache_path(bbox, cache_dir)
    if not out.is_absolute():
        out = ROOT / out
    if out.exists():
        print(f"[gedi-l4a] cached: {out}")
        return out
    try:
        import ee
        import requests
    except ImportError:
        sys.exit("[gedi-l4a] pip install earthengine-api requests")

    ee.Initialize(project=project)
    res = RES_DEG
    region = ee.Geometry.Rectangle([bbox[0]-res, bbox[1]-res, bbox[2]+res, bbox[3]+res])
    ic = ee.ImageCollection(GEDI_L4A_ASSET).filterBounds(region)

    def mask(img):
        return (img.updateMask(img.select("l4_quality_flag").eq(1))
                   .updateMask(img.select("degrade_flag").eq(0)))

    agbd = ic.map(mask).select("agbd").mosaic()
    url = agbd.clip(region).getDownloadURL(
        {"region": region, "scale": scale, "crs": "EPSG:4326", "format": "GEO_TIFF"})
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"[gedi-l4a] downloading AGBD for bbox {bbox} ...")
    r = requests.get(url, timeout=600)
    r.raise_for_status()
    out.write_bytes(r.content)
    print(f"[gedi-l4a] saved → {out}  ({len(r.content)/1e6:.1f} MB)")
    return out


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--project", required=True)
    p.add_argument("--bbox", type=float, nargs=4, metavar=("MINLON", "MINLAT", "MAXLON", "MAXLAT"))
    p.add_argument("--scale", type=float, default=25.0)
    a = p.parse_args()
    if not a.bbox:
        from scripts.fetch_glad_gee import aoi_from_patches
        a.bbox = aoi_from_patches()
    print(fetch_gedi_l4a(a.bbox, a.project, scale=a.scale))
