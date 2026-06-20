# InGARSS 2026 — Submission Guide

**Conference:** 2026 IEEE India Geoscience and Remote Sensing Symposium (InGARSS 2026)
**Dates/venue:** 01–04 December 2026, Hyderabad, India
**Deadline:** **30 June 2026** (extended) · **Submit via EDAS only:** https://edas.info/N34760
**Site:** https://ingarss2026.co.in/  ·  Contact: ingarss2026@gmail.com

## Suggested track
- **Primary — Track 01: Agriculture, Forest and Environment**
- Secondary — Track 06: Machine Learning & AI for Digital Earth

## Requirements (from ingarss2026.co.in/authors and /submit)
| Item | Rule | Status in this paper |
|------|------|----------------------|
| Page limit | ≤5 pages free; 6 pp = ₹1,000/$15; 7 pp = ₹2,000/$30 (max 7) | ~5 pp — **verify on Overleaf** |
| Template | IEEE conference template, **A4** | `\documentclass[conference,a4paper]{IEEEtran}` ✓ |
| Format | Two-column, English, PDF | ✓ (IEEEtran two-column) |
| Paper type | Full paper, original & unpublished | ✓ |
| Plagiarism | ≤30% overall, ≤10% single source | **author to verify (iThenticate/Turnitin)** |
| AI disclosure | Disclose AI content (<25%) in acknowledgments | ✓ Acknowledgment section added |
| Copyright | IEEE eCopyright Form (eCF) in EDAS | done during EDAS submission |
| Registration | ≥1 author at full rate; must present | author action |

## Build the PDF (Overleaf — recommended)
1. Create a new Overleaf project; upload **all** of: `main.tex`, `references.bib`,
   `values.tex`, `IEEEtran.cls`, `IEEEtran.bst`, and the `figures/` folder.
2. Menu → Compiler = **pdfLaTeX**; Main document = `main.tex`.
3. Recompile. Overleaf runs pdfLaTeX + BibTeX automatically.
4. **Check the page count.** If it reaches 6 pages and you want to stay free,
   trim: shorten the Discussion list, or drop 1–2 figures (fig3 panels or fig4
   distributions are the most compressible), or move 2–3 references.

(Local build also works with any full TeX install: `pdflatex main && bibtex main
&& pdflatex main && pdflatex main`. `IEEEtran.cls/.bst` are bundled here.)

## EDAS submission steps
1. Sign in / register at https://edas.info and open https://edas.info/N34760.
2. **Add Paper** → choose **Track 01 (Agriculture, Forest and Environment)**.
3. Enter title, abstract (`abstract.md`), authors + affiliations, keywords.
4. Upload the **PDF**. EDAS checks page size (A4), fonts and margins; fix any
   flags it raises.
5. Tick the 8-item submission checklist (original work, English, IEEE template,
   page limit, AI-content disclosed <25%, plagiarism, deadline).
6. Complete the **IEEE eCopyright (eCF)** when prompted.
7. You can revise the PDF any time **before 30 June 2026**.

## Before you submit — author actions (important)
- **Make the prose your own.** AI assistance must be <25% and disclosed (the
  acknowledgment is in place). Rewrite sentences in your voice and run a
  similarity check (≤30% overall, ≤10% per source).
- **Add affiliation** in `main.tex` if you have an institutional one.
- **Sanity-check every number** against `analysis/results/run_summary.json` — all
  are real, but confirm they read correctly in the compiled PDF.
- Consider one field/inventory caveat sentence if a reviewer asks for ground truth.

## Journal extension
Selected presented papers may be invited to an **IEEE GRSL** special issue — keep
the extended (7-figure) version in `Carbon_Accounting_InGARSS2026.docx` as a basis.
