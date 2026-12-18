"""Least-Cost Grid Connections dashboard: the interactive map and the cost model.

    streamlit run dashboard/app.py

Reads only committed files (outputs/, config/), so it runs without the 2 GB data folder.
"""
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

st.set_page_config(page_title="Least-Cost Grid Connections", page_icon="⚡", layout="wide")


@st.cache_data
def load(version):  # version: output file times, so a pipeline rerun refreshes the cache
    return (pd.read_csv(OUT / "site_results.csv"),
            yaml.safe_load((ROOT / "config" / "costs.yaml").read_text())["cost"],
            (OUT / "tieline_map.html").read_text())


res, cost, map_html = load(version=tuple(p.stat().st_mtime for p in
                                            [OUT / "site_results.csv", OUT / "tieline_map.html"]))
cand = res[res.group == "candidate"]

st.title("Where should a solar farm connect to the power grid?")
st.caption("Least-Cost Grid Connections · a cost-mapping project for Colorado's San Luis Valley")

tab_map, tab_cost = st.tabs(["Map", "How cost is estimated"])

with tab_map:
    st.caption("Red lines: the cheapest route from each solar site to the grid. Dashed lines: the "
               "straight-line shortcut. Triangles: grid substations. Yellow dots: existing solar farms. "
               "Blue dots: possible new sites. Hover over anything for details.")
    st.iframe(map_html, height=680)

with tab_cost:
    st.markdown(f"A power line costs more to build over some land than others. The valley is split into "
                f"30 m squares, and each square's cost starts at **${cost['base_cost_per_mile']['value'] / 1e6:.1f}M "
                f"per mile** (flat, open land) and is multiplied by the factors below. Darker areas on the map "
                f"are more expensive; blue and grey areas are off limits.")

    def m(v):
        return "not allowed" if v == "blocked" else f"×{v}"

    # Group land-cover classes that share a multiplier into one row.
    short = {11: "water", 12: "ice", 21: "light development", 22: "light development", 23: "dense development", 24: "dense development",
             31: "barren", 41: "forest", 42: "forest", 43: "forest", 52: "shrub", 71: "grassland",
             81: "pasture", 82: "crops", 90: "wetland", 95: "wetland"}
    lc = {}
    for code, v in cost["landcover"]["classes"].items():
        names = lc.setdefault(m(v["value"]), [])
        if short[int(code)] not in names:
            names.append(short[int(code)])
    rows = [("Land cover", ", ".join(names), mult) for mult, names in lc.items()]
    lo = 0
    for b in cost["slope"]:
        rows.append(("Steepness", f"{lo}–{b['max_pct']}% grade" if b["max_pct"] else f"over {lo}% grade", m(b["value"])))
        lo = b["max_pct"]
    gap = {}
    for k, v in cost["protected"].items():
        if int(k):
            gap.setdefault(m(v["value"]), []).append(
                {1: "wilderness", 2: "wildlife refuges, parks", 3: "public land (multi-use)", 4: "other public land"}[int(k)])
    rows += [("Protected land", ", ".join(g), mult) for mult, g in gap.items()]
    rows.append(("Next to a road", f"within {cost['roads']['buffer_m']['value']} m (cheaper access)", m(cost["roads"]["multiplier"]["value"])))

    left, right = st.columns([2, 3])
    with left:
        st.table(pd.DataFrame(rows, columns=["Factor", "Applies to", "Cost vs. open land"]).set_index("Factor"))
        st.caption("About 44% of the region is off limits, mostly steep mountains and protected land. "
                   "The multipliers are reasonable placeholders, not quoted industry rates.")
    with right:
        st.image(str(OUT / "figures" / "cost_surface.png"), width="stretch")

st.divider()
st.subheader("About this project")
st.markdown(f"""
**The problem.** Every solar farm needs a new power line to a grid substation. Early on,
developers often guess that cost from the straight-line distance. Real lines have to go around
mountains, wildlife refuges and towns, so the true cost can be very different.

**What I built.** A map-based model of Colorado's San Luis Valley that prices the land for building a
power line, then finds the cheapest route from {len(res)} solar sites to the grid
({(res.group == "existing").sum()} existing farms and {len(cand)} possible new sites). It uses only free
public data (USGS, OpenStreetMap, national land-cover and protected-area maps) and runs end to end
in about two minutes.

**What it found.**
- For most sites the simple guess is close: the cheapest route is typically only {cand.detour_ratio.median() - 1:.0%} longer than a straight line.
- For 1 in 5 sites it is badly wrong: connecting costs 20–86% more, usually because protected land blocks the direct path.
- For 1 in 5 sites, the nearest substation isn't the cheapest one to connect to.
- Today's solar farms sit about {res[res.group == "existing"].straight_line_km.median():.0f} km from the grid, the remaining open sites about {cand.straight_line_km.median():.0f} km: the easy locations are already taken.

**Why it matters.** A screening tool like this flags sites with hidden connection costs before
money is spent on them. Dollar amounts rest on placeholder rates, so the comparisons between sites
are the reliable part.
""")
