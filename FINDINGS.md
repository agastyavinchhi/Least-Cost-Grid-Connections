# TieLine findings: what does a solar farm's grid connection really cost in the San Luis Valley?

**Question:** in Colorado's San Luis Valley, how much does the cheapest grid connection for a
solar farm differ from what straight-line distance to the nearest substation suggests? And do
modelled routes look like the lines developers actually built?

**Method in one line:** a 30 m cost surface built from terrain (USGS 3DEP), land cover (NLCD 2024),
protected land (PAD-US) and roads (OpenStreetMap), with least-cost routes from 30 candidate sites
and 12 existing solar farms to 31 substations of 115 kV or more.

## Five results

1. **On the open valley floor, distance is a good first guess, but it misses the outliers.**
   For the 30 candidate sites the least-cost route is a median of only 9% longer than the
   straight line, and the median cost is within 2% of the distance-based estimate. Ranking the
   sites by distance or by least cost gives nearly the same order (Spearman ρ = 0.95). Six
   sites, though, cost 20–86% more than distance suggests.

2. **Protected land drives the surprises.** The biggest outliers have a straight line that
   crosses land the route cannot. Candidate C00 drops from 7th to 15th cheapest because
   conservation easements on neighbouring ranches force a route 1.56× the straight line, at
   1.86× the naive cost. C13 drops from 20th to 29th because it must detour around the Sangre
   de Cristo Conservation Area and up 10–25% slopes.

3. **For 1 in 5 candidate sites the nearest substation is the wrong target.** Six of 30
   candidates connect more cheaply to a substation farther away. Typically the Alamosa National
   Wildlife Refuge or wetland-reserve easements block the direct path, and the route heads to
   Alamosa Terminal instead. A screening model that only looks up "nearest substation" would
   send these sites to the wrong place.

4. **Existing solar farms were built where connecting is easy.** The 12 USPVDB facilities sit a
   median 6.9 km from a ≥115 kV substation, against 15.5 km for the candidate sites. Their
   routes are only 6% longer than the straight line, and the distance and least-cost rankings
   are identical. Developers appear to have already picked the easy connections.

5. **The routes look realistic where we can check, but we can rarely check.** Only 5 of 12
   facilities could be matched with confidence to a real gen-tie in OpenStreetMap. Five have no
   mapped line, and two were too ambiguous to use. In the clearest case, San Luis Valley
   Solar Ranch, 91% of the modelled route lies within 250 m of the real line (55% for the
   straight line), and both reach the right 230 kV substation. Across the 5 matches the
   least-cost route beats the straight line 2 times, ties once, and loses twice. Most of the
   small plants connect to a utility substation right next door, often 69 kV, which a ≥115 kV
   model cannot reproduce. That is not enough to claim the model reproduces real routing in
   general.

**Robustness:** when every cost multiplier is pulled halfway toward 1.0, or pushed 50% further
from it, 28–29 of 30 candidates keep the same substation. Most rank changes are swaps between
neighbours.

## What this does and does not show

- **Costs are relative, not quotes.** The MISO cost guide was not accessible, so the base cost
  ($1.5 M per mile for 115 kV) and every multiplier are assumptions. The ratios and rankings do
  not depend on the base cost. The dollar totals do.
- **Only the line is costed.** Substation upgrades, interconnection queue position, grid
  capacity, land acquisition and permitting are excluded, and they often cost more than the line.
- **Reaching a substation is not the same as having capacity at it.**
- **The data has gaps.** OSM substation and voltage data are incomplete: 10 substations had no
  voltage tag and were excluded. Small community solar gardens connect to 69 kV substations,
  which this ≥115 kV model does not target.
- **This is a screening exercise, not an engineering or investment recommendation.**

*Full method, data versions and limitations: [README.md](README.md). Reproduce with
`python run_pipeline.py`.*
