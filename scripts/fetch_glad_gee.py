#!/usr/bin/env python3
"""
scripts/fetch_glad_gee.py
=========================
Acquire the GLAD "Global Forest Canopy Height, 2019" 30 m raster (Potapov et al.
2021) for an AOI **from Google Earth Engine**, clipped to the bounding box and
written as a local GeoTIFF. GEE is used ONLY to clip + export; validation stays
in pure Python (analysis/validate_glad.py).

Used two ways:
  * CLI:        python scripts/fetch_glad_gee.py --project EE_PROJECT
  * Imported:   fetch_glad(bbox, project) -> Path   (called automatically by
                validate_glad.py so a new AOI fetches its own GLAD on the fly)

Asset (verified, GEE community catalog / sat-io):
    projects/sat-io/open-datasets/GLAD/GEDI_V27        (global, GFCH 2019)
Pixel values 1-60 = canopy height (m); >60 = water/no-data codes.

Prerequisites (one-time):
    pip install earthengine-api requests
    earthengine authenticate            # Earth Engine account + Cloud project
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

GLAD_ASSET_DEFAULT = "projects/sat-io/open-datasets/GLAD/GEDI_V27"
GLAD_RES_DEG = 0.00025                               # native pixel (~28 m)
DEFAULT_SCALE_M = round(GLAD_RES_DEG * 111_320, 1)   # ≈ 27.8 m


def glad_cache_path(bbox, cache_dir: str = "data/input/glad") -> Path:
    """Deterministic, AOI-keyed filename so each bbox caches its own GLAD tile."""
    tag = "_".join(f"{c:.4f}" for c in bbox)
    return Path(cache_dir) / f"glad_gfch2019_{tag}.tif"


def aoi_from_patches(buffer_deg: float = GLAD_RES_DEG):
    """Union bbox of the DEM patches (+1-px buffer) — the current AOI."""
    import rasterio
    from run import match_patches
    pairs = match_patches(ROOT / "data/input/esri_patches", ROOT / "data/input/dem_patches")
    if not pairs:
        sys.exit("[glad-gee] no matched patches; fetch ESRI/DEM first.")
    L = B = R = T = None
    for _, dem in pairs:
        with rasterio.open(dem) as s:
            b = s.bounds
        L = b.left if L is None else min(L, b.left)
        B = b.bottom if B is None else min(B, b.bottom)
        R = b.right if R is None else max(R, b.right)
        T = b.top if T is None else max(T, b.top)
    return [L - buffer_deg, B - buffer_deg, R + buffer_deg, T + buffer_deg]


def fetch_glad(bbox, project: str, out_path=None, asset: str = GLAD_ASSET_DEFAULT,
               scale=None, drive: bool = False, cache_dir: str = "data/input/glad") -> Path | None:
    """
    Clip+export GLAD GFCH 2019 for `bbox` (minlon,minlat,maxlon,maxlat) to a
    local GeoTIFF and return its path. Cached by bbox: re-running the same AOI
    reuses the file; a new AOI triggers a fresh fetch.
    """
    out = Path(out_path) if out_path else glad_cache_path(bbox, cache_dir)
    if not out.is_absolute():
        out = ROOT / out
    if out.exists():
        print(f"[glad-gee] cached: {out}")
        return out

    try:
        import ee
        import requests
    except ImportError:
        sys.exit("[glad-gee] pip install earthengine-api requests")

    ee.Initialize(project=project)                  # uses `earthengine authenticate` creds
    scale = scale or DEFAULT_SCALE_M
    res = GLAD_RES_DEG
    region = ee.Geometry.Rectangle([bbox[0] - res, bbox[1] - res, bbox[2] + res, bbox[3] + res])

    img = ee.ImageCollection(asset).mosaic()
    img = img.select([ee.String(img.bandNames().get(0))]).rename("canopy_height_m")

    out.parent.mkdir(parents=True, exist_ok=True)
    if drive:
        t = ee.batch.Export.image.toDrive(image=img.clip(region), description=out.stem,
                                          region=region, scale=scale, crs="EPSG:4326",
                                          fileFormat="GeoTIFF", maxPixels=1e10)
        t.start()
        print(f"[glad-gee] Drive export started for {out.stem}; "
              "monitor https://code.earthengine.google.com/tasks, then move the .tif to", out)
        return None

    url = img.clip(region).getDownloadURL(
        {"region": region, "scale": scale, "crs": "EPSG:4326", "format": "GEO_TIFF"})
    print(f"[glad-gee] downloading clipped GLAD for bbox {bbox} ...")
    r = requests.get(url, timeout=600)
    r.raise_for_status()
    out.write_bytes(r.content)
    print(f"[glad-gee] saved → {out}  ({len(r.content)/1e6:.1f} MB)")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", required=True, help="Earth Engine Cloud project id")
    p.add_argument("--bbox", type=float, nargs=4, metavar=("MINLON", "MINLAT", "MAXLON", "MAXLAT"),
                   help="AOI bbox (default: derived from the DEM patches)")
    p.add_argument("--scale", type=float, default=DEFAULT_SCALE_M, help="export pixel size (m)")
    p.add_argument("--out", default=None, help="output path (default: AOI-keyed cache)")
    p.add_argument("--drive", action="store_true", help="export via Google Drive (large AOIs)")
    a = p.parse_args()
    bbox = a.bbox or aoi_from_patches()
    print(f"[glad-gee] AOI bbox: {bbox}")
    out = fetch_glad(bbox, a.project, out_path=a.out, scale=a.scale, drive=a.drive)
    if out:
        print(f"[glad-gee] next: python analysis/validate_glad.py --glad {out}")


if __name__ == "__main__":
    main()
