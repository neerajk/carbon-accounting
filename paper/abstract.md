# Abstract — InGARSS 2026

**Title:** Wall-to-Wall Forest Carbon Accounting from Very-High-Resolution Satellite
Imagery using a DINOv3 Canopy-Height Foundation Model and Chave Allometry: A
Himalayan Case Study

**Author:** Neeraj Karoshi

Spatially explicit, high-resolution forest carbon maps are central to measurement,
reporting and verification (MRV) under national climate commitments, yet operational
products such as the GEDI–Landsat global canopy-height map remain at 30 m resolution
and saturate above 30 m. We present an open, reproducible pipeline that converts
freely available very-high-resolution (VHR) satellite imagery into per-pixel
above-ground biomass and carbon-density estimates. Canopy height is predicted with
CHMv2, a DINOv3 ViT-L/16 backbone with a DPT decoder; forest type is stratified from a
Copernicus GLO-30 digital elevation model; and carbon is derived through the
pantropical Chave (2014) allometric model and the IPCC carbon fraction. We apply the
pipeline to 210 VHR patches (1,449 ha) over the Mussoorie ridge,
Uttarakhand, India, an Oak/Banj-dominated temperate Himalayan landscape. Across the
study area the mean canopy height is 8.63 m (maximum 50.8 m), mean
above-ground biomass proxy is 23.6 Mg/ha, and landscape carbon density is
11.07 MgC/ha (total 16,034 MgC). We quantify, and correct,
a ~15x area-accounting error that arises when the native VHR pixel
footprint (0.263 m^2) is ignored. Validated against the GLAD GFCH 2019
product over 15,328 30 m cells, CHMv2 agrees to RMSE 7.8 m
(bias +2.3 m) — within GLAD's own 6.6–9 m uncertainty. We also outline a
learned forest-type segmentation module (Label-Pixels fully convolutional networks)
to replace the elevation-zone proxy. All code, configuration and figures are released.

**Keywords:** forest carbon, above-ground biomass, canopy height, DINOv3, foundation
models, remote sensing, Himalaya, GEDI, allometry.
