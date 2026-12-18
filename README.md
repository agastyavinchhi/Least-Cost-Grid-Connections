# Least-Cost Grid Connections for solar in Colorado's San Luis Valley

This is prepared for the **NextEra Energy** data science team, as a look at a project I built end to end.

**▶ Interactive dashboard: [DASHBOARD_LINK](DASHBOARD_LINK)**
It shows the map of every route, how the cost model works, and the key findings.

## Research question

> How much does a solar farm's cheapest grid connection differ from what straight-line distance
> to the nearest substation suggests, and do modelled routes resemble the lines actually built?

## What I built

A reproducible Python pipeline (`python run_pipeline.py`, about 2 minutes on cached data) that:

1. **Integrates five large, messy public datasets** (~1.7 GB of raw data) into one 44.5-million-cell
   grid:
   - **Raw sources:** OpenStreetMap (substations, power lines, ~16,000 road segments), the USGS
     solar farm database, USGS elevation (12 tiles), national land cover (a 1.4 GB nationwide
     file, clipped to the region) and protected areas (936 overlapping records).
   - **Joining them:** each source came in a different format, projection and resolution. I
     reprojected, clipped and aligned them all to a common 30 m grid.
   - **Cleaning:** I parsed inconsistent voltage tags, resolved overlapping protected-area
     designations, and linked power lines into a connected network.
2. **Designs a method to price a power line across the landscape.** Every 30 m cell gets a
   construction cost that combines terrain steepness, land type (farmland, forest, wetland,
   developed), protection status and nearness to roads:
   `cost = base rate × land cover × slope × protection × road`. Water, steep mountains and
   wilderness are off limits, which rules out 44% of the region.
3. **Finds the cheapest real-world route for 42 solar sites** (12 existing farms and 30
   candidate sites) to 31 high-voltage substations, in about 10 seconds for all sites. It then
   compares each route with the common shortcut, a straight line to the nearest substation.
   That comparison shows **where the shortcut misprices a site, by how much, and why** (for
   example, a wildlife refuge in the way). It also shows when a farther substation is the
   better choice. These are decisions that change a project's economics before any money is
   committed.
4. **Stress-tests the result:** reruns with every cost multiplier halved and raised 50%, and
   checks routes against real gen-ties traced in OpenStreetMap.

![Least-cost routes vs straight lines](outputs/figures/routes_vs_straight.png)

## Key findings

| | Result |
|---|---|
| **Usually close** | The cheapest route is a median 9% longer than a straight line, and the cost is within 2%. |
| **Sometimes far off** | 6 of 30 candidate sites cost 20–86% more than the straight-line estimate, mostly because protected land blocks the direct path. |
| **Nearest ≠ cheapest** | For 6 of 30 sites, a farther substation is cheaper to reach. |
| **Easy spots are taken** | Existing farms sit a median 7 km from the grid; the remaining candidates sit 16 km away. |
| **Robust** | With multipliers halved or raised 50%, 28–29 of 30 sites keep the same substation. |
| **Validation is limited** | Only 5 of 12 farms have a traceable gen-tie in OpenStreetMap, too few to claim the routes match reality. |

**Impact:** a straight-line screen misprices about 1 in 5 sites. This tool flags those hidden
interconnection costs before money is spent on a site.

## Caveats

- **Placeholder cost rates:** relative comparisons between sites hold; absolute dollar figures
  don't. All rates are in [config/costs.yaml](config/costs.yaml).
- **The line only:** substation upgrades, grid capacity and permitting aren't modelled.
- **OSM gaps:** 10 substations have no voltage tag and are excluded.

More detail: [FINDINGS.md](FINDINGS.md) · [notebook](notebooks/analysis.ipynb) ·
[data sources](data/SOURCES.md)

## Run it

```bash
uv venv -p 3.11 .venv && uv pip install -p .venv -r requirements.txt
.venv/bin/python run_pipeline.py     # downloads ~1.7 GB on first run, then cached
.venv/bin/python -m pytest           # 21 tests
streamlit run dashboard/app.py       # dashboard
```

```
config/costs.yaml   every parameter, each cost with its source
src/                download → prepare → cost → sites → routing → validate → maps
dashboard/          Streamlit app (reads only committed outputs)
outputs/            results CSVs, figures, interactive map
tests/              unit tests
```

OpenStreetMap data © OpenStreetMap contributors (ODbL).
