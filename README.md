# TieLine: least-cost grid connection routing in the San Luis Valley, Colorado

A solar farm connects to the grid through a dedicated line (a **gen-tie**) to a high-voltage
substation. Straight-line distance to the nearest substation is a poor guide to what that line
costs: terrain, land cover and protected land force routes to bend, and some land cannot be
crossed at all.

TieLine builds a 30 m **cost surface** for the six San Luis Valley counties (Alamosa, Conejos,
Costilla, Rio Grande, Saguache, Mineral) plus a 15 km buffer. It then uses a least-cost path
algorithm to find each site's cheapest route to a ≥115 kV substation, and asks two questions:

> How much does the cheapest grid connection differ from what straight-line distance suggests,
> and does the least-cost route resemble the power lines developers actually built?

The short answers are in [FINDINGS.md](FINDINGS.md). The analysis walk-through is in
[notebooks/analysis.ipynb](notebooks/analysis.ipynb).

![cost surface](outputs/figures/cost_surface.png)

---

## Data

Exactly five sources, plus Census TIGER/Line county boundaries for the study area. Each is
downloaded by `src/download.py` and cached in `data/raw/`. URLs, versions and retrieval dates are
in [data/SOURCES.md](data/SOURCES.md).

| # | Source | Version used | Role |
|---|---|---|---|
| 1 | OpenStreetMap via Overpass | snapshot 2026-12-18 | substations (endpoints), power lines (validation), roads (cost discount); place names for map labels only |
| 2 | USPVDB | ver. 4.0, April 2026 | 12 existing solar facilities in the six counties |
| 3 | USGS 3DEP DEM | 1 arc-second "current" tiles (12 tiles, windowed) | elevation → slope |
| 4 | NLCD | Annual NLCD Collection 1.1, **2024** land cover | land cover multiplier |
| 5 | PAD-US | USGS GAP "Protection Status by GAP Status Code" feature service | blocked / high-cost land |

**Deviations from the brief's source notes, and why:**

- **PAD-US:** the PAD-US 4.1 state downloads on ScienceBase now go through a file manager that
  requires sign-in, so the data comes from USGS GAP's public ArcGIS feature service, queried by
  the study-area bounding box (936 features). The service metadata doesn't state the PAD-US
  version number. Proclamation boundaries are dropped (USGS analysis guidance), leaving 707
  Fee, Easement and Designation features.
- **NLCD:** the 2024 land cover is only distributed as a 1.4 GB CONUS zip. The zip is cached and
  only the study-area window is clipped from it (about 8 s locally).
- **OSM voltage:** tags are parsed as `;`-separated volts and the maximum is kept. Of 65
  substations in the study area, 10 have no voltage tag and are excluded (listed in
  `outputs/substations_missing_voltage.csv`). 77 of 284 power lines also have no voltage, but
  validation does not need voltage, so they are kept for it.

## Cost method

```
cell_cost ($/m) = base_cost_per_m × landcover_mult × slope_mult × protected_mult × road_mult
```

Blocked cells (and cells outside the buffered study area) are `+inf`, which `MCP_Geometric`
treats as impassable. All values live in [config/costs.yaml](config/costs.yaml), each with a
`source` field.

**The MISO Transmission Cost Estimation Guide could not be retrieved.** No current edition is
publicly downloadable from misoenergy.org, and the MTEP21 copy filed with the Texas PUC returns
HTTP 403. As the brief instructs, every value below is the brief's placeholder, marked
`assumption`. No MISO values were invented.

| Layer | Condition | Multiplier | Source |
|---|---|---|---|
| Base cost | 115 kV single circuit, flat open land | $1,500,000 / mile (932 $/m) | assumption |
| NLCD | crops, pasture/hay, grassland, shrub/scrub, barren | 1.0 | assumption (brief placeholder) |
| | forest (deciduous, evergreen, mixed) | 1.5 | assumption (brief placeholder) |
| | woody / emergent herbaceous wetlands | 2.0 | assumption (brief placeholder) |
| | developed, open space / low intensity | 2.0 | assumption (brief placeholder) |
| | developed, medium / high intensity | 3.0 | assumption (brief placeholder) |
| | open water, perennial ice/snow | blocked | assumption (brief placeholder) |
| Slope (3DEP) | < 10% | 1.0 | assumption (brief placeholder) |
| | 10–25% | 1.4 | assumption (brief placeholder) |
| | > 25% | blocked | assumption (brief placeholder) |
| PAD-US | GAP 1 or 2 | blocked | assumption (brief placeholder) |
| | GAP 3 | 1.5 | assumption (brief placeholder) |
| | GAP 4 / not protected | 1.0 | assumption (brief placeholder) |
| Roads (OSM) | within 150 m of motorway…residential | 0.8 | assumption (brief placeholder) |

The base cost multiplies every cell equally, so **`cost_ratio`, cost ranks and the choice of
substation do not depend on it**. Only absolute dollar figures do.

Existing power lines are **not** a cost discount, because they are the validation target (that
would make validation circular).

Result: 44% of the buffered study area is blocked: 32.5% by slope > 25%, 21.3% by GAP 1–2
(the two overlap), and 0.2% by water. Many GAP 2 parcels on the valley floor are conservation
easements on private ranches. The brief's rule blocks them, which matters for several
candidate routes (see FINDINGS).

## Routing

- **Endpoints:** 31 OSM substations with maximum voltage ≥ 115 kV in the buffered area. Each
  substation is its centroid, snapped to the nearest passable cell.
  - One addition to the brief: 3 substations tagged `substation=generation` are excluded (San
    Luis Solar, Hooper 1, Alamosa Solar). These are the solar plants' own collector
    substations, not grid connection points. Without this, existing plants "connected" to
    themselves in 60 m. This is configurable via `osm.exclude_substation_types`.
- **Start points:**
  - **Existing:** all 12 USPVDB facilities in the six counties (polygon centroid).
  - **Candidate:** 30 points drawn with seed 42 from 179 points on a 5 km grid that pass every
    filter in the brief: inside the counties, slope < 5%, open land cover, not GAP 1–3, and
    more than 1 km from USPVDB.
- **Algorithm:** `skimage.graph.MCP_Geometric`, 8-connected, with `sampling=(30, 30)`, so
  accumulated cost is in dollars.
  - One run with all substations as sources, then traceback per site. About 10 s on the
    44.5 M-cell grid, with 4.2 GB peak memory. WhiteboxTools was not needed.
- **Metrics (Section 5.4):** `outputs/site_results.csv`, summarised in
  `outputs/routing_summary.md`.
- **Rank-change explanations:** generated automatically from the PAD-US unit names crossed by
  the straight line, the route's slope, forest and GAP 3 shares, and whether the substation
  changed.

## Validation

For each USPVDB facility, OSM `power=line` ways with an endpoint within 500 m of the facility
are followed through connected ways (shared OSM nodes), shortest line-distance first, to the
first substation that is not the plant's own collector. The plant's own collector is a
substation tagged `generation`, or one within 100 m of the facility that is **not** tagged as a
utility substation (transmission, distribution or minor distribution). An adjacent utility
substation is treated as the real connection point. For example, the Public Service Company of
Colorado's Antonio substation, 26 m from San Luis Solar Garden, is where that garden connects.

- Every candidate match is in `outputs/validation_review.csv`.
- Facilities whose lines reach several different substations, or whose trace is over 3× the
  straight distance, are marked **ambiguous** and excluded. Facilities with no line ending
  within 500 m are **failed**.
- Each matched facility is compared with both the least-cost route and the straight line to
  the nearest substation, on: same substation, mean deviation (points every 100 m), share of
  the route within 250 m, and length ratio. Results are in `outputs/validation_results.csv` and
  `outputs/validation_summary.md`.

**Result:** 5 of 12 facilities matched (1 high, 4 medium) and 7 were excluded (5 failed,
2 ambiguous). That clears the brief's floor of 3, but 5 is far too few to support a general
claim.

## Maps

The static maps in `outputs/figures/` are drawn in the analysis CRS (UTM 13N) on a hillshade
computed from the 3DEP DEM. Each has a latitude/longitude graticule, scale bar, north arrow and
Colorado locator inset. Labels for counties, towns (OSM place names), major protected areas
(PAD-US) and substations are placed with a collision check so they don't overlap. The
validation close-ups add NLCD land cover and OSM roads and power lines around each facility.
`outputs/tieline_map.html` is the interactive version, with OSM and USGS Topo basemaps.

| Figure | Shows |
|---|---|
| `layers_check.png` | the six prepared inputs: elevation, slope, land cover, protection status, roads, grid + solar |
| `cost_surface.png` | the cost multiplier per 30 m cell, with blocked land by reason |
| `sites_on_cost.png` | ≥115 kV substations, existing solar and the 30 candidate sites |
| `routes_vs_straight.png` | least-cost routes vs straight lines over the valley floor, labelled with cost ratios |
| `validation_overlay.png` | close-ups of each matched facility: real gen-tie vs model vs straight line |

## Dashboard

An interactive Streamlit dashboard covers the whole project: headline numbers, the interactive
map, a per-site explorer (route, straight line and substations on a map, with the reason the
costs differ), cost-model assumptions, sensitivity, validation and data sources.

```bash
pip install -r requirements.txt
streamlit run app.py
```

It reads only committed files (`outputs/`, including the small GeoJSON layers in `outputs/geo/`,
plus `config/`, `data/SOURCES.md` and `FINDINGS.md`), so it runs on a fresh clone without the
2 GB data folder. It can be deployed as is on Streamlit Community Cloud with `app.py` as the
entry point.

## Key findings

See [FINDINGS.md](FINDINGS.md). In brief:

1. **For candidate sites, straight-line distance mostly gets the ranking right but misses the
   outliers.** Median detour ratio is 1.09 and median cost ratio 1.02. Spearman ρ between
   naive and least-cost rank is 0.95. Still, 6 of 30 sites have a cheaper substation than the
   nearest, and 6 cost over 1.2× the naive estimate (up to 1.86×).
2. **Existing plants sit where connecting is easy.** Median straight-line distance is 6.9 km
   (vs 15.5 km for candidates), detour ratio is 1.06, and the naive and least-cost rankings
   are identical (ρ = 1.0).
3. **Validation is inconclusive.** Both methods pick the actual substation for 3 of 5 matched
   facilities. The least-cost route lies closer to the real line for 2 of 5 (one more is a
   tie). The best case,
   San Luis Valley Solar Ranch, has 91% of its least-cost route within 250 m of the real
   gen-tie (vs 55% for the straight line). The small community solar gardens connect to
   adjacent 69 kV substations, which the ≥115 kV routing cannot reproduce by design.
4. **Robust to the multiplier assumptions:**
   - Substation choice: 29/30 candidates keep their substation in the low scenario, 28/30 in
     the high one.
   - Exact cost rank: 21/30 (low) and 20/30 (high) keep the same rank. Rank changes are mostly
     ±1 swaps between sites with similar cost.

## Limitations

- **Costs are estimates.** The base cost and every multiplier are assumptions (the MISO guide
  was not accessible). Relative comparisons ("site A costs about twice as much to connect as
  site B") are more reliable than any dollar figure.
- **Only the line is costed.** Substation upgrades, grid capacity, interconnection queue
  position, land acquisition and permitting timelines are excluded. In real projects they can
  cost more than the line.
- **Reaching a substation does not mean it has capacity** to accept the solar farm.
- **OSM is incomplete.**
  - 10 substations have no voltage tag and are excluded; some may be ≥ 115 kV.
  - Several substations used for routing have no name or operator (e.g. S30).
  - 5 of 12 facilities have no mapped line ending near them.
- **Validation tests whether routes are realistic, not whether the dollar costs are
  accurate.** With 5 matched facilities it is anecdotal.
  - Small community solar gardens (1–3 MW) connect at distribution voltage to nearby 69 kV
    substations, so comparing them with ≥115 kV routes is structurally unfair.
  - Traced lengths start at the facility edge, while predicted routes start at the facility
    centroid. Length ratios are therefore meaningless for the four matched facilities that sit
    next to their substation (traces of 0.02–0.13 km).
- **The 30 m raster and 8-connected moves** produce slightly zig-zag routes, and very short
  routes are only a few cells long.
- **PAD-US version:** taken from the GAP feature service, whose metadata gives no version
  number. GAP 2 conservation easements on private land are treated as impassable, per the
  brief. In reality a line across an easement may be negotiable.
- **This is a screening exercise, not an engineering or investment recommendation.**

## Reproduce

```bash
cd tieline
uv venv -p 3.11 .venv && uv pip install -p .venv -r requirements.txt
.venv/bin/python run_pipeline.py          # download → prepare → cost → sites → routing → validate → maps → notebook
.venv/bin/python -m pytest                # 21 tests
```

- A first run downloads about 1.7 GB, mostly the CONUS NLCD zip, into `data/raw/`. Later runs
  use the cache.
- To rerun from a later stage, use `run_pipeline.py --from routing`. `--no-notebook` skips
  executing the notebook.
- Every parameter is in `config/costs.yaml`. There are no hard-coded local paths.

### Outputs

| File | Contents |
|---|---|
| `outputs/site_results.csv` | one row per site, all Section 5.4 metrics, ranks and explanation |
| `outputs/routing_summary.md` | distributions, Spearman ρ, largest rank changes |
| `outputs/sensitivity.csv` | substation and rank under low / high multiplier sets |
| `outputs/validation_review.csv` | every facility's candidate gen-tie match and confidence |
| `outputs/validation_results.csv` | metrics for the matched facilities |
| `outputs/validation_summary.md` | headline validation table |
| `outputs/substations_missing_voltage.csv` | OSM substations excluded for missing voltage |
| `outputs/figures/*.png` | layer check, cost surface, sites, routes vs straight lines, validation overlay |
| `outputs/geo/*.geojson` | routes, sites, substations, real gen-ties and counties in WGS84, for the dashboard |
| `app.py` | Streamlit dashboard (`streamlit run app.py`) |
| `outputs/tieline_map.html` | interactive Folium map |

### Repository layout

```
config/costs.yaml     all parameters, each cost value with a source
src/download.py       fetch and cache the five sources, write data/SOURCES.md
src/prepare.py        30 m grid, reprojection, slope, rasterization, OSM parsing
src/cost.py           cost surface from config (+ sensitivity scaling)
src/sites.py          substations, existing and candidate start points
src/routing.py        MCP_Geometric routing, straight-line comparison, sensitivity
src/validate.py       trace real gen-ties in OSM and compute metrics
src/maps.py           static and interactive maps
tests/                voltage parsing, slope, cost surface, routing, metrics
```

OpenStreetMap data © OpenStreetMap contributors (ODbL).
