# 🌲 Carbon Accounting Tool

> Satellite imagery → Canopy Height → Forest Classification → Carbon Stock
> Powered by Meta's CHMv2 (DINOv3) model and Chave 2014 allometry.

---

## What it does

Given a geographic bounding box, this tool:

1. **Fetches satellite patches** from ESRI World Imagery (~0.6m/px)
2. **Fetches elevation data** from Copernicus DEM GLO-30 via Planetary Computer
3. **Predicts canopy height** per patch using Meta's CHMv2 (DINOv3-ViT + DPT head)
4. **Classifies forest type** from elevation (Sal / Chir Pine / Oak / Alpine)
5. **Calculates biomass & carbon** using Chave 2014 allometric equations
6. **Outputs** per-layer GeoTIFFs and a 6-panel diagnostic visualization

```
ESRI tiles ──► CHMv2 inference ──► Canopy Height
                                        │
COP DEM ─────► Forest Classification ──┤
                                        ▼
                              AGB + Carbon Density
                               GeoTIFFs + PNG viz
```

---

## Forest Zones (Uttarakhand)

| Elevation | Forest Type | Wood Density |
|-----------|-------------|--------------|
| 0–1000 m | Sal Forest (*Shorea robusta*) | 0.82 g/cm³ |
| 1000–1800 m | Chir Pine (*Pinus roxburghii*) | 0.49 g/cm³ |
| 1800–2800 m | Oak/Banj (*Quercus*) | 0.72 g/cm³ |
| 2800 m+ | High Alpine | 0.60 g/cm³ |

---

## Setup

```bash
micromamba env create -f environment.yml -y
micromamba activate carbon_tool
huggingface-cli login   # one-time, for CHMv2 weights
```

---

## Usage

### Step 1 — Fetch data (same bbox for both)

```bash
python scripts/fetch_esri_patches.py --bbox 78.05 30.44 78.09 30.47 --zoom 18
python scripts/fetch_dem_patches.py  --bbox 78.05 30.44 78.09 30.47 --zoom 18
```

### Step 2 — Run the pipeline

```bash
python run.py                  # processes 2 patches by default
python run.py --n 5            # process 5 patches
python run.py --n 1 --out_dir data/output/test
```

### Output

```
data/output/
├── tifs/<patch_name>/
│   ├── chm.tif             # Canopy height (m)
│   ├── dem.tif             # Elevation (m)
│   ├── forest_class.tif    # 1=Sal 2=Pine 3=Oak 4=Alpine
│   ├── agb.tif             # Above-ground biomass (Mg/ha)
│   └── carbon_density.tif  # Carbon stock (MgC/ha)
└── visualizations/
    └── <patch_name>_carbon.png   # 6-panel diagnostic figure
```

---

## Carbon Equations

```
DBH     = a × H^b                              (regional allometry)
AGB     = 0.0673 × (ρ × DBH² × H)^0.976       (Chave 2014)
Carbon  = AGB × 0.47                           (IPCC carbon fraction)
```

---

## Stack

- **Model** — `facebook/dinov3-vitl16-chmv2-dpt-head` (HuggingFace)
- **Imagery** — ESRI World Imagery (zoom 18, ~0.6 m/px)
- **DEM** — Copernicus DEM GLO-30 via Microsoft Planetary Computer
- **Device** — Apple Silicon MPS / CUDA / CPU

---

## Running on an NVIDIA GPU (new AOI)

This pipeline runs **inference** with the pretrained CHMv2 model — there is **no
training step** (see the note at the end). Processing a new Area of Interest
(AOI) means *fetch imagery + DEM for the new bounding box, then infer*.

### 1 — Environment (CUDA)
```bash
git clone https://github.com/neerajk/carbon-accounting && cd carbon-accounting
micromamba env create -f environment.yml -y
micromamba activate carbon_tool
# Ensure a CUDA build of PyTorch — match the cuXXX tag to your driver (see pytorch.org/get-started):
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 2 — Hugging Face access (one-time)
The DINOv3/CHMv2 weights are **license-gated** on the Hub.
```bash
huggingface-cli login          # token from huggingface.co/settings/tokens
# then click "Agree and access" on the model page:
#   https://huggingface.co/facebook/dinov3-vitl16-chmv2-dpt-head
```

### 3 — Point the model at the GPU (`config.yaml`)
```yaml
model:
  device: "cuda"      # was "mps"
  dtype: "float16"    # optional: ~half the VRAM, faster
  batch_size: 8       # raise to fill available VRAM
```

### 4 — Fetch the new AOI (identical bbox for both; order = MIN_LON MIN_LAT MAX_LON MAX_LAT)
```bash
python scripts/fetch_esri_patches.py --bbox <minlon minlat maxlon maxlat> --zoom 18
python scripts/fetch_dem_patches.py  --bbox <minlon minlat maxlon maxlat> --zoom 18
```

> **⚠ Re-parameterise for a new ecoregion.** The forest classifier
> (`config.yaml → altitude_zones`) and the allometry (`config/allometry_params.csv`)
> are calibrated for the **Uttarakhand Himalaya** (Sal/Pine/Oak/Alpine by elevation,
> with regional `a, b, ρ`). For an AOI in a different region these MUST be changed,
> or the species classes and carbon values will be invalid for that landscape. The
> canopy-height (CHMv2) and DEM/area steps are region-agnostic; the **classification
> and biomass** steps are not.

### 5 — Run
```bash
python run.py --n 50                 # process 50 patches (per-patch TIFs + viz)
# or, for the whole AOI (loads model once, processes every patch):
python analysis/batch_process.py
```

### Scaling to a large AOI (128 GB workstation)
- Use **`analysis/batch_process.py`** — it loads the model once and processes every
  matched patch, writing real per-patch stats.
- GPU throughput beats the **~1.2 s/patch** measured on this Mac's MPS; raise
  `batch_size` to fill VRAM and set `dtype: float16`.
- Budget disk: each patch ≈ 0.3 MB PNG + 1.3 MB DEM + ~5 output TIFs (~5 MB);
  e.g. ~5,000 patches ⇒ tens of GB of outputs.
- ESRI/DEM fetches are sequential HTTP; for very large bboxes fetch in tiles/chunks.
- `analysis/{gen_values,make_figures}.py` regenerate figures for any AOI, but the
  **paper prose** (`make_docx.py`, `paper/main.tex`) is written for Uttarakhand and
  would need editing for a different study area.

### Expected outputs
Per patch → `data/output/`:
| File | Meaning |
|------|---------|
| `tifs/<patch>/chm.tif` | canopy height (m) |
| `tifs/<patch>/dem.tif` | elevation (m) |
| `tifs/<patch>/forest_class.tif` | 1 Sal / 2 Pine / 3 Oak / 4 Alpine |
| `tifs/<patch>/agb.tif` | above-ground biomass proxy (Mg/ha) |
| `tifs/<patch>/carbon_density.tif` | carbon density (MgC/ha) |
| `visualizations/<patch>_carbon.png` | 6-panel diagnostic figure |

Whole-AOI run → `analysis/results/`: `patch_stats.csv` (one row/patch),
`run_summary.json` (area-weighted totals), `pixel_sample.npz` (pooled pixels).

### Validation against GLAD (automatic, per-AOI)
Predicted canopy heights are validated against the **GLAD GFCH 2019** 30 m product,
fetched from **Google Earth Engine for the current bbox automatically** and cached
per-AOI — so a new AOI fetches its own reference with no manual download.
```bash
pip install earthengine-api && earthengine authenticate     # one-time
# set validation.ee_project in config.yaml (or export EE_PROJECT=<id>), then:
python analysis/validate_glad.py        # derives AOI from patches → fetches GLAD → regresses
```
Outputs `analysis/results/glad_validation.json` (n, R², RMSE, MAE, bias, OLS slope)
and `paper/figures/fig8_glad_validation.png` (scatter + maps). CHMv2 is aggregated to
each 30 m cell as the **p95** (matches GLAD's RH95 top-height). This is a
model-vs-model **inter-comparison** — GLAD itself is RMSE 6.6–9 m and saturates >30 m.
Flags: `--glad <tif>` (explicit raster), `--no-fetch` (offline), `--n N` (subset).

### Note — inference, not training
CHMv2 is a pretrained foundation model [Brandt et al., 2026]; this pipeline only
runs forward passes — **no weights are updated**. Genuine *training* would mean
either (a) **fine-tuning CHMv2**, which needs co-located reference canopy heights
(airborne lidar or GEDI) as labels, or (b) **training the proposed Label-Pixels
forest-type classifier**, which needs labelled forest-type masks. Neither is
implemented in this repo; both are noted as future work in the paper.

---

## Paper (InGARSS 2026)

A publication-grade write-up of this pipeline, built **entirely from real
outputs** of a 210-patch run over the Mussoorie ridge, Uttarakhand, lives in
[`paper/`](paper/):

| File | What |
|------|------|
| `paper/main.tex` + `references.bib` | IEEEtran LaTeX source (Overleaf-ready) |
| `paper/Carbon_Accounting_InGARSS2026.docx` | Word version (same numbers + figures) |
| `paper/abstract.md` | Stand-alone abstract |
| `paper/figures/*.png` | Seven 300-dpi figures |

The numbers are not hand-entered. `analysis/` regenerates everything from the
pipeline:

```bash
PY=$(which python) ./paper/build.sh     # batch → values → figures → docx
```

`analysis/batch_process.py` also **fixes the pixel-area bug** in `patch_stats`
(hard-coded `4 m²/px`): it reads each DEM tile's georeferencing, giving the true
`0.263 m²/px` at this latitude and removing a ~15× bias in area/total-carbon.
See [`paper/README.md`](paper/README.md) for details.
