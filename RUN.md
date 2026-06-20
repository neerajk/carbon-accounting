# RUN — Carbon Accounting Tool (VS Code)

Step-by-step guide to run the pipeline from VS Code on macOS (and the NVIDIA
workstation). Every command is meant for the **VS Code integrated terminal**.

---

## 0. Prerequisites (one-time)

- **Conda env** `carbon_tool` already exists at
  `~/micromamba/envs/carbon_tool`. If not:
  ```bash
  micromamba env create -f environment.yml -y
  ```
- **VS Code** + the **Python extension** (Microsoft).
- **`code` CLI** on PATH: open VS Code → `⇧⌘P` → *Shell Command: Install 'code' command in PATH*.
- **Hugging Face** access to the gated CHMv2 weights (already cached on this Mac):
  ```bash
  huggingface-cli login          # then accept the licence on the model page
  ```
- **Earth Engine** (only for GLAD validation): account + Cloud project, then
  ```bash
  pip install earthengine-api && earthengine authenticate
  ```
  Project is already set in `config.yaml` → `validation.ee_project: skilful-sensor-480715-d2`.

---

## 1. Open the project in VS Code

```bash
cd ~/Desktop/Projects/carbon_accounting_tool
code .                      # opens this folder in VS Code
```

## 2. Select the Python interpreter

Bottom-right status bar should show **`carbon_tool`**. If not:
`⇧⌘P` → **Python: Select Interpreter** →
`/Users/neerajkaroshi/micromamba/envs/carbon_tool/bin/python`
(already pinned in `.vscode/settings.json`).

## 3. Open the integrated terminal and activate the env

```bash
# open terminal: View → Terminal, or press  ^`  (control + backtick)
micromamba activate carbon_tool        # prompt shows (carbon_tool)
python -c "import torch,rasterio,ee; print('env ok', torch.backends.mps.is_available())"
```
> If `python` isn't the env python, use the full path
> `~/micromamba/envs/carbon_tool/bin/python` in place of `python` below.

---

## 4. Run it

### A) Reproduce on the existing AOI (patches already fetched)
```bash
python run.py --n 5                     # process 5 patches → data/output/{tifs,visualizations}
python analysis/batch_process.py        # all 210 patches → analysis/results/*.csv,json
python analysis/validate_glad.py        # auto-fetch GLAD from GEE → metrics + fig8
```

### B) New AOI, end-to-end
```bash
# pick a bounding box: MIN_LON MIN_LAT MAX_LON MAX_LAT  (same for both fetches)
python scripts/fetch_esri_patches.py --bbox 78.05 30.44 78.09 30.47 --zoom 18
python scripts/fetch_dem_patches.py  --bbox 78.05 30.44 78.09 30.47 --zoom 18

python run.py --n 5                     # quick visual check
python analysis/batch_process.py        # full-AOI statistics
python analysis/validate_glad.py        # validation (GLAD auto-fetched for THIS bbox)
```

### C) Validation only
```bash
python analysis/validate_glad.py                 # auto GLAD from GEE (cached per-bbox)
python analysis/validate_glad.py --selftest --n 6   # no GLAD/GEE — proves the code path
python analysis/validate_glad.py --glad path/to/glad.tif   # use a local GLAD raster
python analysis/validate_glad.py --no-fetch      # require a cached raster (offline)
```

### D) Rebuild the paper from current results
```bash
python analysis/gen_values.py           # numbers → paper/values.tex, values.json, abstract.md
python analysis/make_figures.py         # paper/figures/fig1..fig7
python analysis/make_docx.py            # paper/Carbon_Accounting_InGARSS2026.docx
# LaTeX PDF: upload paper/*.tex + references.bib + values.tex + figures/ to Overleaf (pdfLaTeX)
```

### Or use one-click Run configs
`⇧⌘D` (Run & Debug) → pick a numbered config (`1 · Fetch ESRI …` → `6 · Build paper`) → ▶.

---

## 5. NVIDIA GPU / workstation

```bash
# CUDA build of torch (match cuXXX to your driver — see pytorch.org/get-started):
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Then edit `config.yaml`:
```yaml
model:
  device: "cuda"      # was "mps"
  dtype: "float16"    # ~half VRAM, faster
  batch_size: 8       # raise to fill VRAM
```
Large AOI GLAD fetch (exceeds direct-download limit) → export via Drive:
```bash
python scripts/fetch_glad_gee.py --project skilful-sensor-480715-d2 --bbox <...> --drive
```

---

## 6. Expected outputs

| Path | What |
|------|------|
| `data/output/tifs/<patch>/{chm,dem,forest_class,agb,carbon_density}.tif` | per-patch georeferenced layers |
| `data/output/visualizations/<patch>_carbon.png` | 6-panel figure |
| `analysis/results/patch_stats.csv`, `run_summary.json` | per-patch + AOI statistics |
| `analysis/results/glad_validation.json` | n, R², RMSE, MAE, bias, slope vs GLAD |
| `paper/figures/fig8_glad_validation.png` | validation scatter + maps |
| `data/input/glad/glad_gfch2019_<bbox>.tif` | cached GLAD reference for the AOI |

---

## 7. Troubleshooting

- **`CHMv2ImageProcessorFast` / `charset_normalizer` warnings** — cosmetic, ignore.
- **`python` is the wrong interpreter** — run `micromamba activate carbon_tool`, or use the full
  path `~/micromamba/envs/carbon_tool/bin/python`.
- **`auto-fetch needs an Earth Engine project`** — set `validation.ee_project` in `config.yaml`
  (or `export EE_PROJECT=<id>`) and run `earthengine authenticate`.
- **EE first call seems to hang** — the first request after auth can take ~1–3 min (cold start);
  let it finish, or test it fast with `python scripts/fetch_glad_gee.py --project <id>`.
- **Run config error `type debugpy not found`** — in `.vscode/launch.json` change
  `"type": "debugpy"` → `"type": "python"`.
- **No matched patches** — fetch ESRI **and** DEM with the **same `--bbox`** first.
- **Out of memory on the Mac for a big AOI** — process fewer patches (`--n`) or run on the workstation.
