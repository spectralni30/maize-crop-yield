# How the soil parameters are calculated

Step-by-step method behind the 25 soil columns in `maize_district_soil_features.csv`,
produced by `extract_soil_features()` in `maize_yield_prediction_vegetation_soil.ipynb`
(section 4).

---

## Input rasters

Five GeoTIFFs in `Soil_Type_Data/`. All share one grid:

| Property | Value |
|---|---|
| Size | 43,454 × 49,471 px |
| Resolution | 66 m × 66 m |
| CRS | WGS_1984_Lambert_Conformal_Conic (projected metres — **not** lat/lon) |
| Data type | 8-bit unsigned (Byte) |
| NoData | 255 |

They are **categorical**. A pixel value is a class label, not a quantity — value 3 in
the depth layer means "extremely shallow", it is not 3 of anything. Class codes come
from the raster attribute table shipped with each `.tif`:

| Layer | Code → class | Ordered? |
|---|---|---|
| **Depth** | 3 = extremely shallow (<10 cm), 4 = very shallow (10–25 cm), 2 = shallow (25–50 cm), 1 = deep (>50 cm) | Yes |
| **Erosion** | 1 = slight, 2 = moderate, 3 = severe, 4 = very severe/gullied | Yes |
| **Productivity** | 1 = non-productive, 2 = low, 3 = moderately low, 4 = moderate, 5 = high | Yes |
| **Slope** | 1 = level (0–3%), 2 = gentle (3–8%), 3 = moderate (8–15%), 4 = steep (>15%) | Yes |
| **Texture** | 1 = fine, 2 = medium, 3 = coarse, 4 = rocky/non-soil | **No — nominal** |

Note the depth codes are **not** in natural order (3 is the shallowest, 1 the deepest).
This is why the code declares an explicit `ordinal` map rather than using the raw codes.

Two values are excluded everywhere and never treated as a class:

- **0** — "DATA NOT AVAILABLE" in every layer's attribute table
- **255** — the raster nodata value

---

## The calculation, step by step

### Step 1 — Reproject the district coordinate

A district is one lat/lon point. The rasters are in Lambert Conformal Conic metres, so
the point must be reprojected before it can be located in the grid.

```python
xs, ys = rio_transform("EPSG:4326", src.crs, longitudes, latitudes)
row, col = src.index(x, y)
```

Skipping this step is the classic failure mode here — feeding lat/lon straight to
`src.index()` silently returns garbage pixel positions rather than raising an error.

### Step 2 — Read a window around the point

Soil varies across a district, so a single pixel is not representative. A square window
is read around the centre pixel. Half-width in pixels, for a radius of *r* km:

```
half = round(r × 1000 / 66)          # 66 m pixels
window = (2 × half + 1)²  pixels
```

For the default 10 km radius that is `round(10000/66)` = **152 px**, giving a
**305 × 305 = 93,025 pixel** window (roughly 20 km × 20 km).

`boundless=True` lets the window overhang the raster edge; overhang is filled with 255
and dropped in the next step.

### Step 3 — Keep only valid class pixels

```python
valid = arr[np.isin(arr, codes)]     # codes = that layer's class values
```

This single filter removes nodata (255), unmapped area (0), and any edge fill. Every
statistic below is computed over `valid` only, so unmapped area never dilutes a fraction.

### Step 4 — Widen the window if it came back empty

Parts of the Northeast are unmapped, so some windows contain no valid pixel at all. The
extractor retries at progressively wider radii and stops at the first one that returns
data:

```
BUFFER_STEPS_KM = (10, 25, 50)
```

Radii actually needed, for the depth layer:

| Radius | Districts |
|---|---|
| 10 km | 339 |
| 25 km | 19 |
| 50 km | 15 |
| still empty | 13 |

The trade-off is deliberate: a wider window is less specific to the district, but a
coarse soil value beats no value. Only 34 of 386 districts needed widening at all.

### Step 5 — Encode the class mixture

The window holds a **mix** of classes, and this is where the encoding decision lives.

**(a) Area fraction — one column per class.** The share of valid pixels in each class:

$$\text{frac}_{\ell,c} = \frac{\text{count of pixels in class } c}{\text{total valid pixels}}
\qquad\text{so}\qquad \sum_c \text{frac}_{\ell,c} = 1$$

This preserves the mixture. A district that is half deep and half shallow soil is
recorded as such rather than collapsed to a single label. It needs no class ordering, so
it works for nominal texture as well as the ordered layers, and every column lands on a
common 0–1 scale with no further normalisation. **These are the columns the model uses.**

**(b) Ordinal score — one column per ordered layer.** The area-weighted mean rank:

$$\text{score}_\ell = \sum_c \text{frac}_{\ell,c} \times \text{rank}_c$$

One readable number per layer — `soil_productivity_score` $\in$ [1, 5], higher is better;
`soil_depth_score` $\in$ [1, 4], higher is deeper. **Texture gets no score**, because
fine / medium / coarse / rocky has no defensible ordering with respect to yield.

These scores are saved for interpretation but are **not fed to the model** — testing
showed they cost generalisation rather than adding to it (`SOIL_MODEL_README.md` §4).

### Step 6 — Fill districts with no data

13 districts have no valid pixel in any layer even at 50 km; productivity is unmapped
over a slightly wider area, so 4 more are missing that layer alone. All 17 are filled
with their **state mean**:

```python
soil[num] = soil.groupby("STATE")[num].transform(lambda s: s.fillna(s.mean()))
```

Every affected state has other districts with valid data, and soil character tracks
region closely, so a state mean is a much better estimate than a national median. No
district is dropped for want of soil data.

---

## Worked example — Anantapur, Andhra Pradesh

Depth layer, default 10 km radius.

**Steps 1–2.** lat 14.784905, lon 77.777485 → projected to x = 3,762,422.3 m,
y = 2,997,400.9 m → pixel row 37061, col 14409. Window: 305 × 305 = 93,025 px.

**Step 3.** Raw pixel counts in the window: `{1: 51526, 2: 40208, 3: 1291}`.
No 0 or 255 present, so all 93,025 pixels are valid.

**Step 5.** Fractions and the weighted score:

| Code | Class | Count | Fraction | Rank |
|---|---|---|---|---|
| 3 | extremely shallow | 1,291 | 0.013878 | 1 |
| 4 | very shallow | 0 | 0.000000 | 2 |
| 2 | shallow | 40,208 | 0.432228 | 3 |
| 1 | deep | 51,526 | 0.553894 | 4 |
| | **total** | **93,025** | **1.000000** | |

```
soil_depth_score = 0.013878×1 + 0.000000×2 + 0.432228×3 + 0.553894×4
                 = 3.526138
```

Reading it: Anantapur is about 55% deep soil and 43% shallow, with a trace of extremely
shallow — a score of 3.53 on a 1–4 scale. These are exactly the values stored in
`maize_district_soil_features.csv`.

---

## Output columns

27 columns: `STATE`, `District`, and 25 soil features.

| Layer | Fraction columns | Score column |
|---|---|---|
| Depth | `soil_depth_frac_extremely_shallow`, `_very_shallow`, `_shallow`, `_deep` | `soil_depth_score` |
| Erosion | `soil_erosion_frac_slight`, `_moderate`, `_severe`, `_very_severe` | `soil_erosion_score` |
| Productivity | `soil_productivity_frac_non_productive`, `_low`, `_mod_low`, `_moderate`, `_high` | `soil_productivity_score` |
| Slope | `soil_slope_frac_level`, `_gentle`, `_moderate`, `_steep` | `soil_slope_score` |
| Texture | `soil_texture_frac_fine`, `_medium`, `_coarse`, `_rocky` | *(none — nominal)* |

**21 fraction columns** feed the model. The **4 score columns** are for interpretation.

Soil is **static per district** — it has no year dimension, so it joins to the
vegetation table on `STATE` + `District` and repeats across each district's crop years.
That repetition has a consequence for validation, covered in `SOIL_MODEL_README.md` §6.

---

## Re-running the extraction

Results are cached in `maize_district_soil_features.csv`. To recompute, either set
`FORCE_RECOMPUTE_SOIL = True` in the notebook or delete the CSV. A full run reads about
2 GB of raster windows and takes roughly 90 seconds.

---

## Known limitation

A district is treated as a **point plus a fixed-radius window**, not its true boundary.
A 10 km window may reach past a small district's edge, or cover only the middle of a
large one, and it ignores where maize is actually grown within the district.

The fix is a district polygon shapefile: true zonal statistics over real boundaries
would replace the buffer heuristic and sharpen every column above. This is the single
biggest improvement available to the soil pipeline.
