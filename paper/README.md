# Paper — InGARSS 2026 submission

**Title:** Wall-to-Wall Forest Carbon Accounting from Very-High-Resolution Satellite
Imagery using a DINOv3 Canopy-Height Foundation Model and Chave Allometry: A
Himalayan Case Study

Target: IEEE InGARSS 2026, Track 01 *Agriculture, Forest and Environment*
(secondary: Track 06 *Machine Learning & AI for Digital Earth*). Submission
deadline 30 June 2026.

## Contents
| File | Description |
|------|-------------|
| `main.tex` | IEEEtran conference paper (LaTeX source) |
| `references.bib` | Bibliography (all entries verified against primary sources) |
| `values.tex` / `values.json` | **Auto-generated** numbers from the real 210-patch run — do not hand-edit |
| `abstract.md` | Stand-alone abstract for the submission form |
| `figures/*.png` | Seven 300-dpi figures rendered from real outputs |
| `Carbon_Accounting_InGARSS2026.docx` | Word version (same numbers + figures) |
| `build.sh` | One command to regenerate everything from the pipeline |

## Reproduce
```bash
micromamba activate carbon_tool
PY=$(which python) ./paper/build.sh
```

## Compile the LaTeX
No local TeX is required to read the paper (use the `.docx`). To produce the PDF,
upload `main.tex`, `references.bib`, `values.tex` and `figures/` to Overleaf, or
locally:
```bash
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Provenance of the numbers
Every figure and every number in the text is produced by:
1. `analysis/batch_process.py` — runs CHMv2 over all matched ESRI/DEM patches and
   writes `analysis/results/{patch_stats.csv, pixel_sample.npz, run_summary.json}`.
   Pixel ground area is read from each DEM tile's georeferencing (fixing the
   `4 m²/px` assumption in the original `patch_stats`).
2. `analysis/gen_values.py` — derives the LaTeX/JSON value macros.
3. `analysis/make_figures.py` and `analysis/make_docx.py` — render figures and the
   Word document.

Nothing in the paper is hand-entered; re-running `build.sh` reproduces it.
