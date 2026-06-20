#!/usr/bin/env python3
"""
analysis/make_figures.py
========================
Render publication-grade figures from the REAL batch outputs
(analysis/results/*) and the two qualitative example patches in
data/output/tifs/. All numbers come from processed data; nothing is invented.

Figures (paper/figures/, 300 dpi):
  fig1_workflow.png        methodology flow diagram
  fig2_study_area.png      patch grid coloured by elevation and carbon
  fig3_panels.png          representative patch: RGB/CHM/DEM/class/AGB/carbon
  fig4_distributions.png   pooled pixel histograms (CHM, AGB, carbon)
  fig5_height_carbon.png   empirical CHM->carbon vs Chave-2014 theoretical curve
  fig6_zones.png           elevation distribution + forest-class composition
  fig7_gedi_compare.png    CHMv2 (this study) vs GLAD/GEDI 2019 reference
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import Normalize
import matplotlib.cm as cm
import rasterio

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "analysis/results"
FIG = ROOT / "paper/figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.size": 10, "axes.titlesize": 11,
    "axes.labelsize": 10, "figure.dpi": 300, "savefig.dpi": 300,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
})
C_FOREST = {"Non-forest": "#888888", "Sal_Forest": "#1a7a1a",
            "Chir_Pine": "#c8b400", "Oak_Banj": "#8B4513", "High_Alpine": "#add8e6"}
ALLO = {"Sal_Forest": (0.396, 1.089, 0.82), "Chir_Pine": (0.307, 1.138, 0.49),
        "Oak_Banj": (0.235, 1.246, 0.72), "High_Alpine": (0.280, 1.100, 0.60)}


def load():
    df = pd.read_csv(RES / "patch_stats.csv")
    smp = dict(np.load(RES / "pixel_sample.npz"))
    summ = json.loads((RES / "run_summary.json").read_text())
    return df, smp, summ


def carbon_curve(h, params, cfrac=0.47):
    a, b, rho = params
    dbh = a * np.power(h, b)
    agb = 0.0673 * np.power(rho * dbh**2 * h, 0.976)
    return agb * cfrac


# ── Fig 1: workflow ───────────────────────────────────────────────────────────
def fig1():
    fig, ax = plt.subplots(figsize=(7.2, 4.4)); ax.axis("off"); ax.grid(False)
    ax.set_xlim(0, 10); ax.set_ylim(0, 6)
    boxes = [
        (1.4, 4.7, "ESRI World Imagery\n(zoom 18, ~0.51 m/px)", "#dbe9f6"),
        (1.4, 2.9, "Copernicus DEM\nGLO-30 (PC STAC)", "#dbe9f6"),
        (4.2, 4.7, "CHMv2\nDINOv3 ViT-L/16 + DPT\n(per-pixel canopy height)", "#cfe8cf"),
        (4.2, 2.9, "Elevation-zone\nforest classifier", "#cfe8cf"),
        (7.0, 3.8, "Chave 2014 allometry\nDBH = a H^b\nAGB = 0.0673\n(rho D^2 H)^0.976", "#f6e3c5"),
        (7.0, 1.1, "Carbon = AGB x 0.47\n(IPCC fraction)\nGeoTIFF + maps", "#f3cccc"),
    ]
    cn = {}
    for x, y, t, c in boxes:
        b = FancyBboxPatch((x - 1.05, y - 0.5), 2.1, 1.0, boxstyle="round,pad=0.04",
                           fc=c, ec="#333", lw=1.0)
        ax.add_patch(b); ax.text(x, y, t, ha="center", va="center", fontsize=7.6)
        cn[t[:4]] = (x, y)

    def arrow(p0, q0):
        ax.add_patch(FancyArrowPatch(p0, q0, arrowstyle="-|>",
                     mutation_scale=12, lw=1.1, color="#333"))
    # horizontal edges (right side of source -> left side of target)
    arrow((cn["ESRI"][0] + 1.05, cn["ESRI"][1]), (cn["CHMv"][0] - 1.05, cn["CHMv"][1]))
    arrow((cn["Cope"][0] + 1.05, cn["Cope"][1]), (cn["Elev"][0] - 1.05, cn["Elev"][1]))
    arrow((cn["CHMv"][0] + 1.05, cn["CHMv"][1]), (cn["Chav"][0] - 1.05, cn["Chav"][1] + 0.25))
    arrow((cn["Elev"][0] + 1.05, cn["Elev"][1]), (cn["Chav"][0] - 1.05, cn["Chav"][1] - 0.25))
    # vertical edge: bottom of Chave box -> top of Carbon box (clears the text)
    arrow((cn["Chav"][0], cn["Chav"][1] - 0.5), (cn["Carb"][0], cn["Carb"][1] + 0.5))
    ax.set_title("Carbon-accounting pipeline: imagery + elevation → height → biomass → carbon",
                 fontsize=9.5)
    fig.tight_layout(); fig.savefig(FIG / "fig1_workflow.png", bbox_inches="tight"); plt.close(fig)


# ── Fig 2: study area ─────────────────────────────────────────────────────────
def fig2(df):
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0))
    for ax, col, cmap, lab in [
        (axes[0], "dem_mean_m", "terrain", "Mean elevation (m)"),
        (axes[1], "carbon_mean_mgcha", "YlGn", "Mean carbon density (MgC/ha)")]:
        sc = ax.scatter(df["lon"], df["lat"], c=df[col], cmap=cmap, s=42,
                        edgecolor="k", linewidth=0.3, marker="s")
        ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
        ax.set_title(lab, fontsize=10)
        ax.ticklabel_format(useOffset=False, style="plain")
        plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        ax.set_aspect("equal", adjustable="datalim")
    fig.suptitle(f"Study area: {len(df)} patches, Mussoorie ridge, Uttarakhand "
                 f"({df.lat.min():.3f}–{df.lat.max():.3f}°N, "
                 f"{df.lon.min():.3f}–{df.lon.max():.3f}°E)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "fig2_study_area.png", bbox_inches="tight"); plt.close(fig)


# ── Fig 3: representative panel ───────────────────────────────────────────────
def fig3():
    name = "esri_512_part_0_z18_187906_107757"
    tdir = ROOT / "data/output/tifs" / name
    esri = ROOT / "data/input/esri_patches" / f"{name}.png"
    if not tdir.exists():
        print("[fig3] skip — example TIFs missing"); return
    from PIL import Image
    def rd(n):
        with rasterio.open(tdir / n) as s:
            a = s.read(1).astype(float); a[a == -9999.0] = np.nan; return a
    rgb = np.array(Image.open(esri).convert("RGB"))
    chm, dem, fc, agb, carb = (rd("chm.tif"), rd("dem.tif"),
                               rd("forest_class.tif"), rd("agb.tif"), rd("carbon_density.tif"))
    fig, ax = plt.subplots(2, 3, figsize=(10.5, 7.2))
    for a in ax.flat: a.axis("off"); a.grid(False)
    ax[0, 0].imshow(rgb); ax[0, 0].set_title("(a) ESRI imagery (RGB)")
    for a, d, t, cmap, vlab in [
        (ax[0, 1], chm, "(b) Canopy height — CHMv2 (m)", "viridis", "m"),
        (ax[0, 2], dem, "(c) Elevation — COP-DEM (m)", "terrain", "m"),
        (ax[1, 1], agb, "(e) AGB proxy (Mg/ha)", "YlGn", "Mg/ha"),
        (ax[1, 2], carb, "(f) Carbon density (MgC/ha)", "hot_r", "MgC/ha")]:
        im = a.imshow(d, cmap=cmap); a.set_title(t)
        plt.colorbar(im, ax=a, fraction=0.046, pad=0.04).set_label(vlab, fontsize=8)
    names = {0: "Non-forest", 1: "Sal", 2: "Chir Pine", 3: "Oak/Banj", 4: "Alpine"}
    palette = {0: "#888888", 1: "#1a7a1a", 2: "#c8b400", 3: "#8B4513", 4: "#add8e6"}
    rgbc = np.zeros((*fc.shape, 3), np.uint8)
    for code, hexc in palette.items():
        rgbc[fc == code] = [int(hexc[1:3], 16), int(hexc[3:5], 16), int(hexc[5:7], 16)]
    ax[1, 0].imshow(rgbc); ax[1, 0].set_title("(d) Forest class (elevation zones)")
    import matplotlib.patches as mp
    ax[1, 0].legend(handles=[mp.Patch(color=palette[c], label=names[c])
                    for c in names if np.any(fc == c)], loc="lower right", fontsize=7)
    fig.suptitle("Representative patch (part_0): per-pixel outputs of the pipeline", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "fig3_panels.png", bbox_inches="tight"); plt.close(fig)


# ── Fig 4: distributions ──────────────────────────────────────────────────────
def fig4(smp):
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.4))
    specs = [("chm", "Canopy height (m)", "#2c7fb8", (0, 30)),
             ("agb", "AGB proxy (Mg/ha)", "#31a354", None),
             ("carbon", "Carbon density (MgC/ha)", "#d95f0e", None)]
    for a, (k, lab, c, xlim) in zip(ax, specs):
        d = smp[k][smp[k] > 0]
        a.hist(d, bins=60, color=c, alpha=0.85, range=xlim)
        a.axvline(d.mean(), color="k", ls="--", lw=1,
                  label=f"mean={d.mean():.1f}\nmedian={np.median(d):.1f}")
        a.set_xlabel(lab); a.set_ylabel("Pixel count"); a.legend(fontsize=8)
        if xlim: a.set_xlim(*xlim)
    fig.suptitle(f"Per-pixel distributions over vegetated pixels, H$>$0 (n={len(smp['chm']):,} sampled)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "fig4_distributions.png", bbox_inches="tight"); plt.close(fig)


# ── Fig 5: height -> carbon ───────────────────────────────────────────────────
def fig5(smp):
    h, c = smp["chm"], smp["carbon"]
    m = h > 0
    h, c = h[m], c[m]
    bins = np.arange(0, 31, 1.5)
    idx = np.digitize(h, bins)
    xs, mu, sd = [], [], []
    for i in range(1, len(bins)):
        sel = idx == i
        if sel.sum() > 20:
            xs.append((bins[i - 1] + bins[i]) / 2); mu.append(c[sel].mean()); sd.append(c[sel].std())
    xs, mu, sd = map(np.array, (xs, mu, sd))
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.errorbar(xs, mu, yerr=sd, fmt="o", color="#d95f0e", ms=5, capsize=3,
                label="Empirical (binned mean ± SD)", zorder=3)
    hh = np.linspace(0.1, 30, 200)
    for sp, ls in [("Oak_Banj", "-"), ("Chir_Pine", "--"), ("Sal_Forest", ":")]:
        ax.plot(hh, carbon_curve(hh, ALLO[sp]), ls, lw=1.4, label=f"Chave-2014 ({sp})")
    ax.set_xlabel("Canopy height H (m)"); ax.set_ylabel("Carbon density (MgC/ha)")
    ax.set_title("Per-pixel carbon vs. canopy height:\nempirical data against Chave-2014 allometry")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(FIG / "fig5_height_carbon.png", bbox_inches="tight"); plt.close(fig)


# ── Fig 6: elevation + class composition ──────────────────────────────────────
def fig6(df, smp, summ):
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.8))
    ax[0].hist(smp["dem"], bins=50, color="#756bb1", alpha=0.85)
    for bound, lab in [(1000, "Sal|Pine"), (1800, "Pine|Oak"), (2800, "Oak|Alpine")]:
        if smp["dem"].min() < bound < smp["dem"].max():
            ax[0].axvline(bound, color="k", ls="--", lw=1)
            ax[0].text(bound, ax[0].get_ylim()[1] * 0.9, lab, rotation=90, fontsize=7, va="top")
    ax[0].set_xlabel("Elevation (m a.s.l.)"); ax[0].set_ylabel("Pixel count")
    ax[0].set_title("(a) Sampled elevation distribution")
    cf = summ["class_fraction_mean"]
    labs = [k for k in cf if cf[k] > 0]
    vals = [cf[k] * 100 for k in labs]
    ax[1].bar(range(len(labs)), vals, color=[C_FOREST[k] for k in labs], edgecolor="k", lw=0.5)
    ax[1].set_xticks(range(len(labs))); ax[1].set_xticklabels(labs, rotation=20, fontsize=8)
    ax[1].set_ylabel("Mean area fraction (%)"); ax[1].set_title("(b) Forest-class composition")
    for i, v in enumerate(vals): ax[1].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig6_zones.png", bbox_inches="tight"); plt.close(fig)


# ── Fig 7: CHMv2 vs GLAD/GEDI reference ───────────────────────────────────────
def fig7(df, smp, summ):
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.9))
    d = smp["chm"][smp["chm"] > 0]
    ax[0].hist(d, bins=60, range=(0, 35), color="#2c7fb8", alpha=0.8, density=True)
    ax[0].axvline(30, color="red", ls="--", lw=1.3)
    ax[0].text(30.2, ax[0].get_ylim()[1] * 0.7, "GLAD/GEDI 2019\nsaturation ceiling (~30 m)",
               color="red", fontsize=7.5, va="top")
    ax[0].axvline(d.mean(), color="k", ls=":", lw=1, label=f"CHMv2 mean={d.mean():.1f} m")
    ax[0].set_xlabel("Canopy height (m)"); ax[0].set_ylabel("Density")
    ax[0].set_title("(a) CHMv2 height distribution\nvs. GLAD/GEDI reference range"); ax[0].legend(fontsize=8)

    ax[1].grid(False); ax[1].axis("off")
    rows = [["Attribute", "This study (CHMv2)", "GLAD/GEDI 2019"],
            ["Native res.", "~0.51 m/px", "30 m/px"],
            ["Source", "ESRI img + DINOv3", "GEDI RH95 + Landsat"],
            ["Reported R²", "0.86 (global)", "set-aside GEDI/ALS"],
            ["Height ceiling", "no hard cap", "saturates >30 m"],
            ["Pixels / 30 m cell", "~3364", "1"]]
    tb = ax[1].table(cellText=rows, loc="center", cellLoc="left")
    tb.auto_set_font_size(False); tb.set_fontsize(7.6); tb.scale(1, 1.35)
    for j in range(3): tb[0, j].set_facecolor("#dbe9f6"); tb[0, j].set_text_props(weight="bold")
    ax[1].set_title("(b) Scale & method comparison", fontsize=10)
    fig.suptitle("Independent validation framing against GLAD/GEDI global canopy height", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "fig7_gedi_compare.png", bbox_inches="tight"); plt.close(fig)


def main():
    df, smp, summ = load()
    fig1(); fig2(df); fig3(); fig4(smp); fig5(smp); fig6(df, smp, summ); fig7(df, smp, summ)
    print("[figures] wrote 7 figures to", FIG)


if __name__ == "__main__":
    main()
