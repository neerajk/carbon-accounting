#!/usr/bin/env python3
"""
analysis/make_docx.py
=====================
Generate the Word (.docx) version of the paper from the SAME real values
(paper/values.json) and figures (paper/figures/) used by the LaTeX build.
Output: paper/Carbon_Accounting_InGARSS2026.docx
"""
from __future__ import annotations
import json
from pathlib import Path

from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "paper/figures"
V = json.loads((ROOT / "paper/values.json").read_text())

REFS = [
    "R. Dubayah et al., “The Global Ecosystem Dynamics Investigation: High-resolution laser ranging of the Earth’s forests and topography,” Science of Remote Sensing, vol. 1, 100002, 2020.",
    "P. Potapov et al., “Mapping global forest canopy height through integration of GEDI and Landsat data,” Remote Sensing of Environment, vol. 253, 112165, 2021.",
    "M. Oquab et al., “DINOv2: Learning robust visual features without supervision,” Transactions on Machine Learning Research, 2024.",
    "O. Siméoni et al., “DINOv3,” arXiv:2508.10104, 2025.",
    "J. Tolan et al., “Very high resolution canopy height maps from RGB imagery using self-supervised vision transformer and convolutional decoder trained on aerial lidar,” Remote Sensing of Environment, vol. 300, 113888, 2024.",
    "J. Brandt et al., “CHMv2: Improvements in global canopy height mapping using DINOv3,” arXiv:2603.06382, 2026. Model: facebook/dinov3-vitl16-chmv2-dpt-head.",
    "R. Ranftl, A. Bochkovskiy, and V. Koltun, “Vision transformers for dense prediction,” in Proc. IEEE/CVF ICCV, 2021, pp. 12179–12188.",
    "J. Chave et al., “Improved allometric models to estimate the aboveground biomass of tropical trees,” Global Change Biology, vol. 20, no. 10, pp. 3177–3190, 2014.",
    "J. Chave et al., “Towards a worldwide wood economics spectrum,” Ecology Letters, vol. 12, no. 4, pp. 351–366, 2009.",
    "IPCC, 2006 IPCC Guidelines for National Greenhouse Gas Inventories, Vol. 4 (AFOLU). IGES, Japan, 2006. Default carbon fraction CF = 0.47.",
    "European Space Agency and Airbus, “Copernicus DEM — Global Digital Elevation Model (GLO-30),” 2022, doi:10.5270/ESA-c5d3d65.",
    "Forest Survey of India, India State of Forest Report 2021. MoEFCC, Government of India, 2021.",
    "T. Jucker et al., “Allometric equations for integrating remote sensing imagery into forest monitoring programmes,” Global Change Biology, vol. 23, no. 1, pp. 177–190, 2017.",
    "O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional networks for biomedical image segmentation,” in MICCAI, 2015, pp. 234–241.",
    "Z. Zhang, Q. Liu, and Y. Wang, “Road extraction by deep residual U-Net,” IEEE Geosci. Remote Sens. Lett., vol. 15, no. 5, pp. 749–753, 2018.",
    "V. B. Guthula, “Label-Pixels: A tool for semantic segmentation of remote sensing images using fully convolutional networks,” GitHub, 2020. https://github.com/venkanna37/Label-Pixels",
]


def add_heading(doc, text, size=12):
    p = doc.add_paragraph()
    r = p.add_run(text); r.bold = True; r.font.size = Pt(size)
    p.space_before = Pt(8)
    return p


def body(doc, text, justify=True):
    p = doc.add_paragraph(text)
    if justify:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for r in p.runs:
        r.font.size = Pt(10)
    return p


def equation(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text); r.italic = True; r.font.size = Pt(10)
    return p


def figure(doc, fname, caption, width=6.4):
    if not (FIG / fname).exists():
        return
    doc.add_picture(str(FIG / fname), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(caption); r.italic = True; r.font.size = Pt(8.5)


def main():
    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(10)

    t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("Wall-to-Wall Forest Carbon Accounting from Very-High-Resolution "
                  "Satellite Imagery using a DINOv3 Canopy-Height Foundation Model and "
                  "Chave Allometry: A Himalayan Case Study")
    r.bold = True; r.font.size = Pt(15)

    a = doc.add_paragraph(); a.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ar = a.add_run("Neeraj Karoshi\nIndependent Researcher — Carbon Accounting Tool Project\n"
                   "neerajvkaroshi@gmail.com")
    ar.font.size = Pt(10)

    ab = doc.add_paragraph()
    abr = ab.add_run("Abstract—"); abr.bold = True; abr.font.size = Pt(9)
    abt = ab.add_run(
        "Spatially explicit, high-resolution forest carbon maps are central to "
        "measurement, reporting and verification (MRV) under national climate commitments, "
        "yet operational products such as the GEDI–Landsat global canopy-height map remain "
        "at 30 m resolution and saturate above 30 m. We present an open, reproducible pipeline "
        "that converts freely available very-high-resolution (VHR) satellite imagery into "
        "per-pixel above-ground biomass and carbon-density estimates. Canopy height is predicted "
        "with CHMv2, a DINOv3 ViT-L/16 backbone with a DPT decoder [6]; forest type is stratified "
        "from a Copernicus GLO-30 DEM; and carbon is derived through the pantropical Chave (2014) "
        "allometric model [8] and the IPCC carbon fraction [10]. We apply the pipeline to "
        f"{V['nPatches']} VHR patches ({V['studyArea']} ha) over the Mussoorie ridge, Uttarakhand, "
        "India, an Oak/Banj-dominated temperate Himalayan landscape. Across the study area the mean "
        f"canopy height is {V['chmMean']} m (maximum {V['chmMax']} m), mean above-ground biomass "
        f"proxy is {V['agbMean']} Mg/ha, and landscape carbon density is {V['carbonLandscape']} MgC/ha. "
        f"We quantify, and correct, a ~{V['areaBias']}x area-accounting error that arises when the "
        f"native VHR pixel footprint ({V['pixelArea']} m²) is ignored. Validated against the GLAD GFCH "
        f"2019 product over {V['gladN']} 30 m cells, CHMv2 agrees to RMSE {V['gladRMSE']} m "
        f"(bias {V['gladBias']} m) — within GLAD's own 6.6–9 m uncertainty. We also outline a learned "
        "forest-type segmentation module (Label-Pixels FCNs) to replace the elevation-zone proxy. "
        "All code, configuration and figures are released.")
    abt.font.size = Pt(9); abt.italic = True

    kw = doc.add_paragraph()
    kr = kw.add_run("Index Terms—forest carbon, above-ground biomass, canopy height, DINOv3, "
                    "foundation models, remote sensing, Himalaya, GEDI, allometry.")
    kr.font.size = Pt(9); kr.italic = True

    add_heading(doc, "I. Introduction")
    body(doc, "Forests are a central component of the terrestrial carbon cycle, and credible carbon "
              "accounting underpins national greenhouse-gas inventories, REDD+ and voluntary carbon "
              "markets. India’s nationally determined contribution includes an additional carbon sink "
              "of 2.5–3.0 billion tonnes of CO2-equivalent through forest and tree cover, which requires "
              "spatially explicit, repeatable and verifiable estimates of forest carbon stocks.")
    body(doc, "Spaceborne lidar from GEDI [1] and its fusion with Landsat time-series [2] have enabled the "
              "first globally consistent 30 m canopy-height maps. These products are invaluable at regional "
              "to global scales but are limited for plot-level monitoring: a single 30 m cell aggregates "
              f"structural variation across roughly {V['pixelsPerGedi']} VHR pixels, and the model saturates for "
              "canopies taller than 30 m [2]. In parallel, self-supervised vision transformers [3, 4] trained "
              "on large satellite corpora have produced sub-metre canopy-height models [5, 6] that resolve "
              "individual crowns from ordinary RGB imagery.")
    body(doc, "This paper integrates such a foundation model into an end-to-end, open-source carbon-accounting "
              "pipeline and applies it to a temperate Himalayan landscape. Our contributions are: (i) a "
              "reproducible workflow that turns freely available VHR imagery and a public DEM into per-pixel "
              "carbon-density maps using CHMv2 [6] and Chave allometry [8]; (ii) a quantitative, georeferenced "
              f"area-accounting correction that removes a ~{V['areaBias']}x bias present when the VHR pixel footprint "
              "is approximated rather than read from the data; (iii) a real characterisation of canopy and carbon "
              f"distributions over {V['nPatches']} patches; and (iv) an honest assessment of limitations together "
              "with a concrete path to learned forest-type segmentation and GEDI-based validation.")

    add_heading(doc, "II. Study Area and Data")
    body(doc, f"The study area is a ~{V['studyArea']} ha tract on the Mussoorie ridge, Uttarakhand, India "
              f"(approximately {V['latRange']}°N, {V['lonRange']}°E), with elevations spanning "
              f"{V['elevMin']}–{V['elevMax']} m above sea level. The region lies in the lower-to-middle "
              "Himalaya and is dominated by Oak/Banj (Quercus spp.) forest with a Chir Pine (Pinus roxburghii) "
              "component at lower elevations [12].")
    body(doc, "Optical imagery. We use ESRI World Imagery at zoom level 18 (~0.51 m/px at this latitude), retrieved "
              "as 512x512 RGB patches (each a 2x2 stitch of 256 px web-map tiles). The true ground sampling, derived "
              f"from the tile geometry, gives a pixel footprint of {V['pixelArea']} m².")
    body(doc, "Elevation. Copernicus DEM GLO-30 [11] is obtained through the Microsoft Planetary Computer STAC API "
              "and reprojected/resampled to match each optical patch, providing co-registered elevation for "
              "forest-type stratification.")

    add_heading(doc, "III. Methodology")
    body(doc, "The pipeline (Fig. 1) comprises four stages: canopy-height prediction, forest-type stratification, "
              "allometric carbon estimation, and georeferenced aggregation.")
    figure(doc, "fig1_workflow.png", "Fig. 1. End-to-end pipeline: VHR imagery drives the CHMv2 canopy-height model; "
           "the DEM drives elevation-zone stratification; Chave (2014) allometry and the IPCC carbon fraction convert "
           "height and wood density to per-pixel carbon density.")

    add_heading(doc, "A. Canopy Height: CHMv2 (DINOv3 + DPT)", 11)
    body(doc, "We predict per-pixel canopy height with the publicly released CHMv2 model [6], "
              "facebook/dinov3-vitl16-chmv2-dpt-head. CHMv2 couples a DINOv3 ViT-L/16 self-supervised backbone [4], "
              "pre-trained on a large satellite-image corpus, with a dense prediction transformer (DPT) decoding head [7]. "
              "Relative to its DINOv2-based predecessor [5], CHMv2 reports an improvement in global height R2 from 0.53 "
              "to 0.86 [6]. Inference is run patchwise on RGB input; predicted heights are clamped to be non-negative.")

    add_heading(doc, "B. Forest-Type Stratification", 11)
    body(doc, "In the absence of a co-located species map, forest type is stratified from elevation using Himalayan "
              "vegetation zones [12]: Sal (<1000 m), Chir Pine (1000–1800 m), Oak/Banj (1800–2800 m), and high "
              "alpine (>2800 m). Each zone fixes the allometric and wood-density parameters used downstream. This "
              "elevation proxy is a deliberate first-order simplification, replaced by a learned classifier in "
              "Section VII.")

    add_heading(doc, "C. Allometric Carbon Estimation", 11)
    body(doc, "For each forested pixel we estimate above-ground biomass with the pantropical Chave (2014) model [8]. "
              "A regional height–diameter relation provides diameter at breast height D from canopy height H, and "
              "biomass follows from D, H and wood specific gravity rho:")
    equation(doc, "D = a·H^b ;   AGB = 0.0673·(rho·D²·H)^0.976 ;   C = 0.47·AGB")
    body(doc, "where the carbon fraction 0.47 is the IPCC default [10] and rho is taken per forest type from the global "
              "wood-density spectrum [9]. The coefficients (a, b, rho) are supplied through configuration and are intended "
              "to be calibrated to local inventory data.")

    add_heading(doc, "D. Georeferenced Area Accounting", 11)
    body(doc, "Carbon density is reported per hectare, so converting per-pixel values to landscape totals requires the "
              "true pixel ground area. We read each DEM tile’s EPSG:4326 bounds and compute the footprint from the "
              f"tile geometry, yielding {V['pixelArea']} m² at this latitude. An earlier fixed assumption of 4 m²/px "
              f"(2 m resolution) overstates area — and therefore total carbon — by a factor of ~{V['areaBias']}. All totals "
              "below use the georeferenced footprint.")

    add_heading(doc, "IV. Results")
    figure(doc, "fig3_panels.png", "Fig. 2. Representative patch: (a) ESRI VHR imagery; (b) CHMv2 canopy height; "
           "(c) Copernicus DEM elevation; (d) elevation-zone forest class; (e) Chave AGB proxy; (f) carbon density.")
    body(doc, f"Over the {V['nPatches']} processed patches ({V['studyArea']} ha), canopy height averages {V['chmMean']} m "
              f"with a 95th percentile of {V['chmPzero']} m and a maximum of {V['chmMax']} m; mean canopy cover "
              f"(height ≥ 1 m) is {V['canopyCover']}%. The landscape is a mix of Oak/Banj ({V['fracOak']}% of area) and "
              f"Chir Pine ({V['fracPine']}%), consistent with the {V['elevMin']}–{V['elevMax']} m elevation band. "
              f"The mean above-ground biomass proxy is {V['agbMean']} Mg/ha and the area-weighted carbon density "
              f"is {V['carbonLandscape']} MgC/ha, giving a total of {V['carbonTotal']} MgC over the study area.")
    figure(doc, "fig4_distributions.png", "Fig. 3. Per-pixel distributions over vegetated pixels: canopy height, "
           "above-ground biomass proxy, and carbon density.")
    body(doc, "The per-pixel distributions (Fig. 3) are right-skewed, as expected for a managed temperate forest with a "
              "continuous understorey and a sparse tall-tree tail. The empirical relationship between canopy height and "
              "carbon density (Fig. 4) closely tracks the Oak/Banj Chave curve, confirming that the per-pixel carbon field "
              "is governed by the height field through the allometry.")
    figure(doc, "fig5_height_carbon.png", "Fig. 4. Per-pixel carbon density vs. canopy height (binned mean ± SD) against "
           "the Chave (2014) curves for three forest types.")

    add_heading(doc, "V. Validation Against GLAD/GEDI 2019")
    body(doc, "We validate the predicted heights against the GLAD Global Forest Canopy Height 2019 product [2], a 30 m "
              "Landsat–GEDI map of RH95 top height. The georeferenced CHMv2 patches are mosaicked and aggregated to each "
              "GLAD 30 m cell as the 95th-percentile height (matching GLAD's RH95 semantics) and the co-located values are "
              f"regressed over the AOI (Fig. 5). Across {V['gladN']} overlapping cells the agreement is RMSE {V['gladRMSE']} m, "
              f"MAE {V['gladMAE']} m and bias {V['gladBias']} m, with Pearson r = {V['gladR']} (R² = {V['gladRtwo']}) and an "
              f"OLS slope of {V['gladSlope']}.")
    body(doc, "We read this honestly as a cross-scale consistency check, not ground truth, for two reasons. First, the "
              "discrepancy is the same magnitude as GLAD's own reported error — RMSE 6.6 m vs. GEDI and 9.07 m vs. airborne "
              "lidar [2] — so the two products agree to within the reference's uncertainty. Second, the modest R² is expected "
              f"from the two-order-of-magnitude scale jump (~0.51 m to 30 m), GLAD's saturation above 30 m (only "
              f"{V['fracOverThirty']}% of our pixels exceed it), the mixed acquisition dates of the ESRI mosaic vs. GLAD-2019, "
              f"and the steep Himalayan terrain in which spaceborne references are least reliable. The cell-mean aggregate "
              f"brackets GLAD from below (bias {V['gladMeanBias']} m), confirming that the per-pixel canopy field straddles "
              "GLAD's top-height estimate. A footprint-level GEDI L2A validation is the planned next step.")
    figure(doc, "fig8_glad_validation.png", "Fig. 5. Validation against GLAD GFCH 2019: CHMv2 cell p95 vs. GLAD height over "
           f"{V['gladN']} 30 m cells (left; 1:1 dashed, OLS solid), and GLAD vs. CHMv2 p95 on the same 30 m grid (right).")

    add_heading(doc, "VI. Discussion and Limitations")
    body(doc, "We report limitations explicitly. (1) Allometric domain. Chave (2014) is calibrated on tropical trees; applying "
              "it to temperate Himalayan Oak, Pine and alpine vegetation is an extrapolation, and the height–diameter "
              "coefficients (a, b) here are regional approximations that must be calibrated against local inventory plots [13]. "
              "(2) Per-pixel application. A tree-level allometry is applied per pixel as a first-order biomass proxy; it does not "
              "resolve stand density or crown overlap, so absolute biomass should be interpreted as a relative index pending field "
              "calibration. (3) Forest-type proxy. Elevation zoning cannot capture within-zone species mixtures or land use. "
              "(4) Imagery provenance. ESRI World Imagery is a mosaic of varying date and sensor, introducing radiometric and "
              "temporal heterogeneity. (5) Height ceiling and shadows. VHR canopy-height models can underestimate very tall or "
              "deeply shadowed canopies. The area-accounting correction of Section III-D, by contrast, is exact given the tile "
              "geometry and removes a large systematic bias.")

    add_heading(doc, "VII. Toward Learned Forest-Type Segmentation")
    body(doc, "The elevation proxy is the weakest link in the stratification. We are integrating a learned semantic-segmentation "
              "module based on the open Label-Pixels toolkit [16], which implements U-Net, SegNet and Residual U-Net architectures "
              "[14, 15] for fully convolutional classification of remote-sensing imagery. Trained on the same VHR patches with "
              "forest-type labels, such a classifier would replace elevation zoning with image-based species/land-cover "
              "discrimination and supply per-pixel (a, b, rho) selection. Combined with the 30 m GLAD/GEDI validation described "
              "above, this defines a complete, testable MRV workflow; reported accuracy figures await labelled training data and "
              "are deliberately omitted here.")

    add_heading(doc, "VIII. Conclusion")
    body(doc, "We presented an open, reproducible pipeline that derives per-pixel forest carbon from freely available VHR imagery "
              "using a DINOv3 canopy-height foundation model and Chave allometry, demonstrated it over "
              f"{V['nPatches']} patches of temperate Himalayan forest, and corrected a large area-accounting bias by using true "
              "georeferenced pixel footprints. The method bridges the resolution gap between sub-metre imagery and 30 m global "
              "canopy products and provides a concrete path — learned forest-type segmentation plus GEDI-based validation — "
              "toward operational, plot-scale carbon MRV. Code and figures: https://github.com/neerajk/carbon-accounting")

    add_heading(doc, "Acknowledgment of AI-Assisted Tools")
    body(doc, "In accordance with the InGARSS 2026 author policy, the author discloses that an AI coding assistant was used "
              "to help scaffold the data-processing and figure-generation scripts and to copy-edit prose. All experimental "
              "design, data processing, numerical results, figures and conclusions were produced and verified by the author; "
              "AI-generated content constitutes less than 25% of this manuscript. The pretrained CHMv2 model [6] is used only "
              "for inference of canopy height.")

    add_heading(doc, "References")
    for i, r in enumerate(REFS, 1):
        p = doc.add_paragraph()
        run = p.add_run(f"[{i}] {r}"); run.font.size = Pt(8.5)

    out = ROOT / "paper/Carbon_Accounting_InGARSS2026.docx"
    doc.save(str(out))
    print("[docx] wrote", out)


if __name__ == "__main__":
    main()
