# Maize Yield Prediction — Vegetation + Soil

Documentation for `maize_yield_prediction_vegetation_soil.ipynb`.

This notebook extends the earlier vegetation-only model by adding soil properties
extracted from the five rasters in `Soil_Type_Data/`.

---

## 1. Inputs and outputs

**Inputs**

| File | Content |
|---|---|
| `maize_district_features_consolidated.csv` | MODIS NDVI (`N1`–`N11`), EVI (`E1`–`E11`), district lat/lon, yield. 933 district-years, 386 districts, 2019–2021 |
| `Soil_Type_Data/Soil Depth/SOILDEPTH.tif` | Soil depth, 4 classes |
| `Soil_Type_Data/Soil Erosion/SOILEROSION.tif` | Erosion severity, 4 classes |
| `Soil_Type_Data/Soil Productivity/SOILPRODUCTIVITY.tif` | Productivity, 5 classes |
| `Soil_Type_Data/Soil Slope/SOILSLOPE.tif` | Slope, 4 classes |
| `Soil_Type_Data/Soil Texture/SOILTEXTURE.tif` | Texture, 4 classes |

**Outputs**

| File | Content |
|---|---|
| `maize_district_soil_features.csv` | Extracted soil features, one row per district (cached — delete to force re-extraction) |
| `maize_yield_vegetation_soil_model.joblib` | Fitted pipeline + feature list + soil layer registry |

**Target:** `Yield (Tonne/Hectare)`

---

## 2. The soil rasters

All five layers share one grid: 43,454 × 49,471 px at 66 m resolution, in a
WGS-1984 Lambert Conformal Conic projection (not lat/lon). District coordinates
are reprojected from EPSG:4326 before sampling.

They are **categorical** rasters — pixel value 3 in the depth layer means
"extremely shallow", not "3 of something". Class codes come from the raster
attribute table shipped with each `.tif` and are declared explicitly in the
notebook so the encoding is reproducible.

Value `0` ("DATA NOT AVAILABLE") and nodata `255` are excluded from every
statistic rather than treated as a class.

---

## 3. How soil is extracted

Each district is a single lat/lon point, but soil varies across a district, so
soil is sampled over a **square window around the point** — a 10 km radius by
default.

The rasters have an unmapped block over parts of the Northeast, so some windows
land entirely on no-data. The extractor retries at **10 → 25 → 50 km** until it
finds valid pixels. Radius needed, for the soil depth layer:

| Radius needed | Districts |
|---|---|
| 10 km | 339 |
| 25 km | 19 |
| 50 km | 15 |
| still unresolved | 13 |

**13 districts** have no valid pixel in *any* layer even at 50 km — Arunachal
Pradesh 3, Manipur 3, Mizoram 2, Nagaland 1, Tripura 4. Productivity is unmapped
over a slightly wider area than the other four layers, so **4 further districts**
are missing that layer alone: **17 districts in total** receive some fill.

All of them are filled with their **state mean** — every affected state has other
districts with valid data, and soil tracks region closely, so a state mean beats a
national median. No district was dropped for lack of soil data.

---

## 4. Encoding — the important part

The sampling window contains a **mix of soil classes**, so the encoding question
is how to turn that mixture into numbers. Four encodings were computed and
tested against each other:

**(a) Area-fraction (compositional) — this is what the model uses.**
For each class, the share of valid pixels in that class:

```
frac(layer, class) = pixels in class / total valid pixels     (sums to 1 per layer)
```

Order-free (so it works for nominal texture too), preserves the mixture, and
every column is already on a common 0–1 scale.

**(b) Ordinal** — area-weighted mean rank, one number per layer, e.g.
`soil_productivity_score` $\in$ [1, 5]. Applied only to the four genuinely ordered
layers. **Texture is never rank-encoded** — fine / medium / coarse / rocky has no
defensible ordering with respect to yield.

**(c) One-hot of the dominant (modal) class.**

**(d) Shannon diversity** — how mixed the district's soil is.

### What the comparison showed

Each variant scored with the same LightGBM under 5-fold CV:

| Encoding | Soil features | Random R² | Grouped R² |
|---|---|---|---|
| vegetation only (baseline) | 0 | 0.7026 | 0.6000 |
| **(a) fractions** | **21** | **0.7712** | **0.6344** |
| (a)+(b) fractions + ordinal | 25 | 0.7768 | 0.6131 |
| (a)+(b)+(c) + dominant one-hot | 46 | 0.7757 | 0.6099 |
| (a)+(b)+(c)+(d) + diversity | 51 | 0.7811 | 0.6263 |
| (b)+(c) ordinal + one-hot, no fractions | 25 | 0.7313 | 0.5862 |

Two conclusions:

1. **Fractions carry the signal.** The variant that removes the fractions is the
   worst of the lot and drops *below* the vegetation-only baseline under grouped
   CV. What matters is the mixture within a district; a rank or a modal label
   collapses it.

2. **The other three encodings do not pay for themselves.** They move random-CV R²
   by a hair and cost grouped-CV R². They are near-deterministic functions of the
   fractions, so they give the model more ways to fingerprint a district without
   adding information about soil.

**Decision: the model uses fractions only** (21 features). Ordinal scores are still
written to `maize_district_soil_features.csv` because they are readable per-district
soil quality numbers, but they are not fed to the model.

Label-encoding raw class codes as one integer column was never used — it imposes
a false distance on nominal texture and discards the mixture.

---

## 5. Model

46 features: 25 vegetation/spatial (lat, lon, lat×lon, 11 NDVI, 11 EVI) + 21 soil
fractions. Median imputation fitted inside the pipeline on the training fold only.
80/20 split, `random_state=42` — the same split as the vegetation-only notebook, so
the numbers are directly comparable.

| Model | RMSE | MAE | R² |
|---|---|---|---|
| **LightGBM** | **0.8063** | **0.5984** | **0.8296** |
| Voting Ensemble (LGB+GB+XGB) | 0.8151 | 0.5852 | 0.8258 |
| Gradient Boosting | 0.8762 | 0.6341 | 0.7987 |
| Random Forest | 0.8950 | 0.6408 | 0.7900 |
| XGBoost | 0.9043 | 0.6563 | 0.7856 |

LightGBM is saved. Note the Voting Ensemble has the better MAE — if typical-case
error matters more than large-error penalty for your use, prefer it.

### Did soil help?

Same split, Voting Ensemble, with and without the soil block:

| Feature set | R² | RMSE |
|---|---|---|
| Vegetation + spatial only | 0.7873 | 0.9007 |
| Vegetation + spatial + soil | 0.8258 | 0.8151 |
| **soil contribution** | **+0.0385** | **−0.0856** |

---

## 6. The caveat that matters

Soil is **static per district** while yield varies by year, and each district
contributes ~3 crop-years. A random split therefore puts other years of the *same*
district in the training set, and the static soil vector can act as a **district
fingerprint** the model uses to recall that district's yield level — rather than
actually reading its soil.

Holding the model and folds constant and changing only the CV scheme:

| | Vegetation only | + soil | Soil contribution |
|---|---|---|---|
| Random 5-fold | 0.7026 | 0.7712 | **+0.069** |
| Grouped 5-fold (by district) | 0.6000 | 0.6344 | **+0.034** |

**About half the apparent gain is district memorisation.** The surviving half is
real, and the fractions-only encoding was chosen precisely because it is the
variant that holds up under grouped CV.

Note the absolute levels too: predicting an **unseen district** (R² ≈ 0.63) is a
materially harder problem than predicting **another year of a known district**
(R² ≈ 0.83).

> Quote the 80/20 numbers when comparing against the earlier notebook.
> Quote the grouped numbers when setting expectations for a new district.

---

## 7. Running it

Requires `rasterio` (already installed) alongside the existing pandas / sklearn /
xgboost / lightgbm stack.

Run top to bottom. First run extracts soil from the rasters (~90 s, reads ~2 GB of
raster windows) and caches to `maize_district_soil_features.csv`; later runs load
the cache in under a second. Set `FORCE_RECOMPUTE_SOIL = True` to re-extract.

---

## 8. Worth doing next

- **District polygon shapefile.** The single biggest improvement available. True
  zonal statistics over real district boundaries would replace the point-buffer
  heuristic and sharpen every soil feature.
- **Soil × vegetation interactions.** Soil plausibly modulates how much yield a
  given NDVI trajectory delivers.
- **Climate indices.** The consolidated CSV already carries CDD, CWD, RX1day,
  RX5day, SDII, TX90p, TN90p and WSDI columns that this notebook does not use.
