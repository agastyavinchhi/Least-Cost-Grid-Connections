"""TieLine dashboard.

    streamlit run app.py

Reads only files committed to the repo (outputs/, config/, data/SOURCES.md, FINDINGS.md),
so it runs on a fresh clone without the 2 GB data folder or re-running the pipeline.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import altair as alt
import pandas as pd
import folium
import streamlit as st
import yaml

ROOT = Path(__file__).parent
OUT = ROOT / "outputs"
FIG = OUT / "figures"
GEO = OUT / "geo"

# Categorical slots from the reference palette (validated for two series).
C_CAND, C_EXIST = "#257de0", "#f47230"
C_LC, C_SL, C_ACTUAL = "#ec4647", "#191919", "#257de0"
GROUP_SCALE = alt.Scale(domain=["candidate", "existing"], range=[C_CAND, C_EXIST])

st.set_page_config(page_title="TieLine: least-cost grid connections", page_icon="⚡", layout="wide")


# ---------------------------------------------------------------- data
@st.cache_data
def load():
    res = pd.read_csv(OUT / "site_results.csv")
    subs = json.loads((GEO / "substations.geojson").read_text())
    sub_names = {f["properties"]["sub_id"]: (f["properties"]["name"] or "", f["properties"]["max_kv"])
                 for f in subs["features"]}

    def sub_label(sid):
        name, kv = sub_names.get(sid, ("", None))
        return f"{sid} {name} ({kv:.0f} kV)".replace("  ", " ") if kv else sid

    res["name"] = res["name"].fillna("")
    res["nearest_label"] = res.nearest_substation.map(sub_label)
    res["route_label"] = res.route_substation.map(sub_label)
    res["naive_cost_m"] = res.naive_cost / 1e6
    res["least_cost_m"] = res.least_cost / 1e6
    return dict(
        res=res,
        sens=pd.read_csv(OUT / "sensitivity.csv"),
        vres=pd.read_csv(OUT / "validation_results.csv"),
        vrev=pd.read_csv(OUT / "validation_review.csv"),
        missing=pd.read_csv(OUT / "substations_missing_voltage.csv"),
        cfg=yaml.safe_load((ROOT / "config" / "costs.yaml").read_text()),
        geo={k: json.loads((GEO / f"{k}.geojson").read_text())
             for k in ["substations", "sites", "routes", "actual_genties", "counties"]},
    )


D = load()
RES = D["res"]
CAND = RES[RES.group == "candidate"]
EXIST = RES[RES.group == "existing"]


def md_file(path: Path, drop_title=True) -> str:
    text = path.read_text()
    if drop_title:
        text = re.sub(r"^# .*\n", "", text, count=1)
    return text


def figure(name: str, caption: str):
    st.image(str(FIG / name), caption=caption, width="stretch")


def spearman(df):
    return df.naive_rank.corr(df.least_rank, method="spearman")


# ---------------------------------------------------------------- pages
def overview():
    st.title("TieLine")
    st.markdown(
        "#### What does a solar farm's grid connection really cost in Colorado's San Luis Valley?\n"
        "A 30 m cost surface built from terrain, land cover, protected land and roads, with "
        "least-cost gen-tie routes from **30 candidate sites** and **12 existing solar farms** to "
        "**31 substations of 115 kV or more**. Each route is compared with the usual shortcut: "
        "a straight line to the nearest substation."
    )

    st.subheader("Candidate sites (n = 30)")
    c = st.columns(3) + st.columns(2)
    c[0].metric("Detour (median)", f"{CAND.detour_ratio.median():.2f}×", help="route length ÷ straight-line length")
    c[1].metric("Cost ratio (median)", f"{CAND.cost_ratio.median():.2f}×", help="least-cost ÷ distance-based cost")
    c[2].metric("Cost > 1.2× naive", f"{(CAND.cost_ratio > 1.2).sum()} of {len(CAND)}")
    c[3].metric("Not the nearest sub.", f"{CAND.different_substation.sum()} of {len(CAND)}")
    c[4].metric("Spearman ρ", f"{spearman(CAND):.2f}")

    st.subheader("Existing solar farms (n = 12)")
    c = st.columns(3) + st.columns(2)
    c[0].metric("Detour (median)", f"{EXIST.detour_ratio.median():.2f}×")
    c[1].metric("Cost ratio (median)", f"{EXIST.cost_ratio.median():.2f}×")
    c[2].metric("Distance (median)", f"{EXIST.straight_line_km.median():.1f} km",
                help=f"Straight line to the nearest substation; candidates: {CAND.straight_line_km.median():.1f} km")
    c[3].metric("Not the nearest sub.", f"{EXIST.different_substation.sum()} of {len(EXIST)}")
    c[4].metric("Spearman ρ", f"{spearman(EXIST):.2f}")

    st.divider()
    findings = md_file(ROOT / "FINDINGS.md")
    st.markdown(findings)


def data_page():
    st.title("Study area and data")
    st.markdown(
        "Six counties (Alamosa, Conejos, Costilla, Rio Grande, Saguache, Mineral) plus a 15 km "
        "buffer, on a 30 m grid in NAD83 / UTM 13N: 6,923 × 6,429 cells (44.5 million)."
    )
    figure("layers_check.png", "The six prepared input layers on the analysis grid")
    st.subheader("Sources")
    text = (ROOT / "data" / "SOURCES.md").read_text()
    rows = [[c.strip().strip("`") for c in line.strip("|").split("|")]
            for line in text.splitlines() if line.startswith("| ") and not line.startswith("| Key")]
    src = pd.DataFrame(rows, columns=["Key", "Version", "Retrieved", "File", "URL"])
    st.dataframe(src[["Key", "Version", "Retrieved", "URL"]], hide_index=True, width="stretch",
                 column_config={"Version": st.column_config.TextColumn(width="large"),
                                "URL": st.column_config.LinkColumn("Download URL", width="medium")})
    st.caption("TIGER/Line county boundaries define the study area; the five analysis sources are OSM, "
               "USPVDB, 3DEP, NLCD and PAD-US. OSM place names are used only for map labels.")
    notes = text.split("## Notes", 1)[-1]
    with st.expander("Queries, tiles and the MISO cost guide"):
        st.markdown("#### Notes" + notes.replace("## ", "#### "))
    st.subheader("Substations excluded for a missing voltage tag")
    st.caption("OSM substations with no voltage can't be confirmed as ≥115 kV, so routing skips them.")
    st.dataframe(D["missing"][["osm_id", "name", "operator", "substation"]].fillna(""), hide_index=True,
                 width="stretch")


def cost_page():
    st.title("Cost model")
    cfg = D["cfg"]["cost"]
    base = cfg["base_cost_per_mile"]["value"]
    st.markdown(
        f"Each 30 m cell costs **base × land cover × slope × protection × road**. The base is "
        f"**${base:,.0f} per mile** for a {cfg['voltage_kv']['value']} kV line on flat, open land. "
        "Some cells are blocked outright."
    )
    st.warning(
        "Every value below is an **assumption**: the MISO Transmission Cost Estimation Guide could "
        "not be retrieved. The base cost scales every dollar figure equally, so cost ratios, ranks "
        "and substation choice don't depend on it. The multipliers do; see the Sensitivity page."
    )

    def fmt(v):
        return "blocked" if v == "blocked" else f"×{v}"

    rows = [("Land cover (NLCD)", f"{k} {v['name']}", fmt(v["value"]))
            for k, v in cfg["landcover"]["classes"].items()]
    lo = 0
    for b in cfg["slope"]:
        hi = b["max_pct"]
        rows.append(("Slope", f"{lo}–{hi}%" if hi else f"> {lo}%", fmt(b["value"])))
        lo = hi
    names = {0: "not protected", 1: "GAP 1", 2: "GAP 2", 3: "GAP 3", 4: "GAP 4"}
    rows += [("Protection (PAD-US)", names[int(k)], fmt(v["value"])) for k, v in cfg["protected"].items()]
    rows.append(("Roads (OSM)", f"within {cfg['roads']['buffer_m']['value']} m of a road",
                 fmt(cfg["roads"]["multiplier"]["value"])))
    c = st.columns(3)
    c[0].metric("Blocked overall", "44.4%")
    c[1].metric("By slope > 25%", "32.5%")
    c[2].metric("By GAP 1–2", "21.3%")
    st.caption("Shares of the buffered study area; a cell can be blocked for more than one reason.")
    figure("cost_surface.png", "Cell cost multiplier, with blocked land by reason")
    st.subheader("Multipliers")
    st.dataframe(pd.DataFrame(rows, columns=["Factor", "Class", "Multiplier"]), hide_index=True,
                 width="stretch", height=36 * (len(rows) + 1))


def routes_page():
    st.title("Least-cost routes vs straight lines")
    group = st.segmented_control("Sites", ["Both", "Candidates", "Existing"], default="Both")
    df = {"Candidates": CAND, "Existing": EXIST}.get(group, RES)

    tip = [alt.Tooltip("site_id", title="Site"), alt.Tooltip("name", title="Name"),
           alt.Tooltip("naive_cost_m", title="Distance-based $M", format=".1f"),
           alt.Tooltip("least_cost_m", title="Least-cost $M", format=".1f"),
           alt.Tooltip("cost_ratio", title="Cost ratio", format=".2f"),
           alt.Tooltip("detour_ratio", title="Detour ratio", format=".2f"),
           alt.Tooltip("route_label", title="Connects to")]

    left, right = st.columns(2)
    with left:
        st.markdown("**Least-cost vs distance-based cost ($M)**  \nAbove the line = costs more than distance suggests.")
        mx = float(max(df.naive_cost_m.max(), df.least_cost_m.max())) * 1.05
        diag = alt.Chart(pd.DataFrame({"x": [0, mx]})).mark_line(color="#9c9c9c", strokeDash=[4, 4], strokeWidth=1) \
            .encode(x="x:Q", y="x:Q")
        pts = alt.Chart(df).mark_circle(size=90, opacity=0.9, stroke="white", strokeWidth=2).encode(
            x=alt.X("naive_cost_m:Q", title="Straight line to nearest substation ($M)", scale=alt.Scale(domain=[0, mx])),
            y=alt.Y("least_cost_m:Q", title="Least-cost route ($M)", scale=alt.Scale(domain=[0, mx])),
            color=alt.Color("group:N", scale=GROUP_SCALE, title=None, legend=alt.Legend(orient="top-left")),
            tooltip=tip)
        lbl = alt.Chart(df[df.cost_ratio > 1.2]).mark_text(align="left", dx=7, dy=-4, fontSize=11, color="#191919") \
            .encode(x="naive_cost_m:Q", y="least_cost_m:Q", text="site_id")
        st.altair_chart((diag + pts + lbl).properties(height=430), width="stretch")
    with right:
        st.markdown("**Cost ratio by site**  \nLeast-cost ÷ distance-based. Dashed line = 1.2.")
        bars = alt.Chart(df).mark_bar(cornerRadiusEnd=4, height=9).encode(
            y=alt.Y("site_id:N", sort=alt.EncodingSortField("cost_ratio", order="descending"), title=None),
            x=alt.X("cost_ratio:Q", title="Cost ratio", scale=alt.Scale(domain=[0, 2])),
            color=alt.Color("group:N", scale=GROUP_SCALE, legend=None), tooltip=tip)
        rule = alt.Chart(pd.DataFrame({"x": [1.2]})).mark_rule(strokeDash=[4, 4], color="#666").encode(x="x:Q")
        one = alt.Chart(pd.DataFrame({"x": [1.0]})).mark_rule(color="#9c9c9c").encode(x="x:Q")
        st.altair_chart((bars + one + rule).properties(height=max(300, 18 * len(df))), width="stretch")

    st.markdown("**Rank change** (least-cost rank − distance rank, within each group). Positive = cheaper-looking than it really is.")
    rc = df[df.rank_change != 0]
    ch = alt.Chart(rc).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("site_id:N", sort=alt.EncodingSortField("rank_change", order="descending"), title=None),
        y=alt.Y("rank_change:Q", title="Places moved"),
        color=alt.Color("group:N", scale=GROUP_SCALE, legend=None),
        tooltip=tip + [alt.Tooltip("naive_rank", title="Distance rank"), alt.Tooltip("least_rank", title="Least-cost rank"),
                       alt.Tooltip("explanation", title="Why")])
    st.altair_chart(ch.properties(height=260), width="stretch")

    figure("routes_vs_straight.png", "All routes on the cost surface")

    st.subheader("All results")
    cols = ["site_id", "group", "name", "straight_line_km", "route_km", "detour_ratio", "naive_cost_m",
            "least_cost_m", "cost_ratio", "nearest_label", "route_label", "naive_rank", "least_rank",
            "rank_change", "explanation"]
    st.dataframe(df[cols], hide_index=True, width="stretch", column_config={
        "straight_line_km": st.column_config.NumberColumn("Straight km", format="%.1f"),
        "route_km": st.column_config.NumberColumn("Route km", format="%.1f"),
        "detour_ratio": st.column_config.NumberColumn("Detour", format="%.2f×"),
        "naive_cost_m": st.column_config.NumberColumn("Naive $M", format="%.1f"),
        "least_cost_m": st.column_config.NumberColumn("Least-cost $M", format="%.1f"),
        "cost_ratio": st.column_config.NumberColumn("Cost ratio", format="%.2f×"),
        "nearest_label": "Nearest substation", "route_label": "Cheapest substation",
        "naive_rank": st.column_config.NumberColumn("Naive rank", format="%d"),
        "least_rank": st.column_config.NumberColumn("LC rank", format="%d"),
        "rank_change": st.column_config.NumberColumn("Δ rank", format="%+d"),
        "explanation": st.column_config.TextColumn("Why", width="large"),
    })
    st.download_button("Download site_results.csv", (OUT / "site_results.csv").read_bytes(), "site_results.csv")


def _features(fc, **match):
    return [f for f in fc["features"] if all(f["properties"].get(k) == v for k, v in match.items())]


def _bounds(coords):
    xs, ys = [c[0] for c in coords], [c[1] for c in coords]
    return min(xs), min(ys), max(xs), max(ys)


def explorer_page():
    st.title("Site explorer")
    labels = {r.site_id: f"{r.site_id} · {r.name}" if r.name else f"{r.site_id} · candidate site"
              for r in RES.itertuples()}
    default = list(labels).index("C13") if "C13" in labels else 0
    sid = st.selectbox("Site", list(labels), index=default, format_func=labels.get)
    r = RES.set_index("site_id").loc[sid]

    c = st.columns(3) + st.columns(2)
    c[0].metric("Straight line", f"{r.straight_line_km:.1f} km")
    c[1].metric("Least-cost route", f"{r.route_km:.1f} km", f"{r.detour_ratio:.2f}× detour", delta_color="off")
    c[2].metric("Least cost", f"${r.least_cost_m:.1f}M", f"{r.cost_ratio:.2f}× naive",
                delta_color="inverse" if r.cost_ratio != 1 else "off")
    c[3].metric("Rank (least-cost)", f"{int(r.least_rank)} of {int((RES.group == r.group).sum())}",
                f"{int(r.rank_change):+d} vs distance rank" if r.rank_change else "same as distance rank",
                delta_color="inverse" if r.rank_change else "off")
    c[4].metric("Substation reached", r.route_substation, help=r.route_label)
    near = (f"not the nearest one ({r.nearest_label})" if r.different_substation else "also the nearest one")
    st.info(f"Connects to **{r.route_label}**, {near}.  \n**Why:** {r.explanation}")

    g = D["geo"]
    m = folium.Map(tiles="OpenStreetMap", control_scale=True)
    folium.TileLayer(tiles="https://basemap.nationalmap.gov/arcgis/rest/services/USGSTopo/MapServer/tile/{z}/{y}/{x}",
                     attr="USGS The National Map", name="USGS Topo").add_to(m)
    folium.GeoJson(g["counties"], name="Counties",
                   style_function=lambda f: {"color": "#333", "weight": 1.2, "fill": False}).add_to(m)
    styles = {"straight_to_route_substation": ("Straight line to the substation reached", "#888", 2, "4 6"),
              "straight_to_nearest": ("Straight line to nearest substation", "#191919", 2.5, "6 6"),
              "least_cost": ("Least-cost route", C_LC, 4, None)}
    pts = []
    actual = _features(g["actual_genties"], site_id=sid)
    if actual:
        folium.GeoJson({"type": "FeatureCollection", "features": actual}, name="Real gen-tie (OSM)",
                       style_function=lambda f: {"color": C_ACTUAL, "weight": 9, "opacity": 0.45}).add_to(m)
    for kind, (name, color, w, dash) in styles.items():
        feats = _features(g["routes"], site_id=sid, kind=kind)
        if kind == "straight_to_route_substation" and not r.different_substation:
            continue
        for f in feats:
            geom = f["geometry"]
            for part in (geom["coordinates"] if geom["type"] == "MultiLineString" else [geom["coordinates"]]):
                pts += part
        if feats:
            folium.GeoJson({"type": "FeatureCollection", "features": feats}, name=name,
                           style_function=lambda f, c=color, w=w, d=dash: {"color": c, "weight": w, "dashArray": d}
                           ).add_to(m)
    used = {r.route_substation, r.nearest_substation}
    for f in g["substations"]["features"]:
        p = f["properties"]; lon, lat = f["geometry"]["coordinates"]
        on = p["sub_id"] in used
        folium.RegularPolygonMarker([lat, lon], number_of_sides=3, rotation=30, radius=9 if on else 6,
                                    color="white", weight=1.5, fill_color="#ec4647" if on else "#9c9c9c",
                                    fill_opacity=1,
                                    tooltip=f"{p['sub_id']} {p['name'] or ''} ({p['max_kv']:.0f} kV)",
                                    ).add_to(m)
        if on:
            pts.append([lon, lat])
    for f in g["sites"]["features"]:
        p = f["properties"]; lon, lat = f["geometry"]["coordinates"]
        me = p["site_id"] == sid
        folium.CircleMarker([lat, lon], radius=9 if me else 5, color="white", weight=2, fill_opacity=1,
                            fill_color="#191919" if me else (C_CAND if p["group"] == "candidate" else C_EXIST),
                            tooltip=f"{p['site_id']} {p['name'] or ''} ({p['group']})").add_to(m)
    folium.LayerControl(collapsed=True).add_to(m)
    x0, y0, x1, y1 = _bounds(pts)
    m.fit_bounds([[y0, x0], [y1, x1]], padding=(30, 30))
    st.iframe(m.get_root().render(), height=560)
    st.caption("Red: least-cost route · black dashed: straight line to the nearest substation · grey dashed: "
               "straight line to the substation actually reached (when different) · wide blue: the real gen-tie "
               "traced in OSM (matched existing farms only). Red triangles: nearest and cheapest substations; "
               "black dot: the selected site.")


def sensitivity_page():
    st.title("Sensitivity to the cost assumptions")
    st.markdown(
        "Every multiplier's distance from 1 was scaled by **0.5** (low) and **1.5** (high), e.g. forest ×1.5 "
        "becomes ×1.25 and ×1.75. Blocked stays blocked. All routes were then recomputed."
    )
    s = D["sens"]
    rows = []
    for grp, d in s.groupby("group"):
        for sc in ["low", "high"]:
            rows.append(dict(group=grp, scenario=sc,
                             same_substation=f"{d[f'{sc}_same_substation'].sum()} of {len(d)}",
                             same_rank=f"{d[f'{sc}_same_rank'].sum()} of {len(d)}"))
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="content", column_config={
        "same_substation": "Keeps its substation", "same_rank": "Keeps its exact rank"})
    st.markdown("**Rank in each scenario, candidate sites**")
    c = s[s.group == "candidate"].melt(id_vars="site_id", value_vars=["low_rank", "base_rank", "high_rank"],
                                       var_name="scenario", value_name="rank")
    c["scenario"] = c.scenario.str.replace("_rank", "")
    order = ["low", "base", "high"]
    line = alt.Chart(c).mark_line(strokeWidth=2, color="#9c9c9c", opacity=0.6).encode(
        x=alt.X("scenario:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("rank:Q", scale=alt.Scale(reverse=True, domain=[1, 30], nice=False), title="Least-cost rank (1 = cheapest)"),
        detail="site_id:N")
    moved = set(s[(s.group == "candidate") & ~(s.low_same_rank & s.high_same_rank)].site_id)
    hl = alt.Chart(c[c.site_id.isin(moved)]).mark_line(strokeWidth=2, color=C_CAND, point=alt.OverlayMarkDef(size=60)) \
        .encode(x=alt.X("scenario:N", sort=order), y="rank:Q", detail="site_id:N",
                tooltip=["site_id", "scenario", "rank"])
    lab = alt.Chart(c[(c.scenario == "high")]).mark_text(align="left", dx=6, fontSize=10, color="#666") \
        .encode(x=alt.X("scenario:N", sort=order), y="rank:Q", text="site_id")
    st.altair_chart((line + hl + lab).properties(height=520, width=420))
    st.caption("Blue: sites whose rank changes in at least one scenario. Most changes are ±1 swaps between sites of similar cost.")
    st.dataframe(s, hide_index=True, width="stretch")


def validation_page():
    st.title("Validation against gen-ties actually built")
    st.markdown(
        "Each USPVDB facility's real gen-tie was traced through connected OSM power lines to the first "
        "substation that isn't the plant's own collector, then compared with the least-cost route and with "
        "the straight line to the nearest substation."
    )
    rev = D["vrev"]
    counts = rev.confidence.value_counts()
    c = st.columns(4)
    for i, k in enumerate(["high", "medium", "ambiguous", "failed"]):
        c[i].metric(k.capitalize(), int(counts.get(k, 0)))
    st.caption("High + medium (5) are used for metrics. Failed = no mapped line ends within 500 m of the facility.")

    v = D["vres"]
    long = pd.concat([
        v.assign(method="Least-cost route", dev=v.lc_mean_deviation_m, within=v.lc_share_within,
                 same=v.lc_same_substation),
        v.assign(method="Straight line", dev=v.sl_mean_deviation_m, within=v.sl_share_within,
                 same=v.sl_same_substation),
    ])
    long["label"] = long.site_id + " " + long.facility
    scale = alt.Scale(domain=["Least-cost route", "Straight line"], range=[C_LC, C_SL])
    left = right = st.container()
    with left:
        st.markdown("**Mean distance to the real line (m, log scale)** — lower is better")
        ch = alt.Chart(long).mark_point(filled=True, size=110, opacity=0.9).encode(
            y=alt.Y("label:N", title=None, axis=alt.Axis(labelLimit=320)), x=alt.X("dev:Q", scale=alt.Scale(type="log"), title="metres"),
            color=alt.Color("method:N", scale=scale, title=None, legend=alt.Legend(orient="top")),
            shape=alt.Shape("method:N", legend=None),
            tooltip=["label", "method", alt.Tooltip("dev", format=",.0f", title="mean deviation m")])
        st.altair_chart(ch.properties(height=260), width="stretch")
    with right:
        st.markdown("**Share of the route within 250 m of the real line** — higher is better")
        ch = alt.Chart(long).mark_point(filled=True, size=110, opacity=0.9).encode(
            y=alt.Y("label:N", title=None, axis=alt.Axis(labelLimit=320)), x=alt.X("within:Q", axis=alt.Axis(format="%"), title=None,
                                                     scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("method:N", scale=scale, title=None, legend=alt.Legend(orient="top")),
            shape=alt.Shape("method:N", legend=None),
            tooltip=["label", "method", alt.Tooltip("within", format=".0%")])
        st.altair_chart(ch.properties(height=260), width="stretch")

    summary = md_file(OUT / "validation_summary.md")
    summary = re.sub(r"USPVDB facilities:.*?\n(Used in metrics.*?\n)?", "", summary)
    st.markdown(summary)
    st.info("Most matched farms are small community solar gardens that connect to an adjacent utility "
            "substation, often 69 kV, which a ≥115 kV routing model can't reproduce by design. Five matches "
            "are too few for a general claim.")
    figure("validation_overlay.png", "Close-ups: real gen-tie (blue) vs least-cost route (red) vs straight line")
    st.subheader("Every facility's match")
    st.dataframe(rev[["site_id", "facility", "confidence", "substation_name", "substation_kv", "traced_km", "note"]],
                 hide_index=True, width="stretch")


def map_page():
    st.title("Interactive map")
    st.caption("Use the layer control (top right) to switch basemaps and layers. Hover for details.")
    st.iframe((OUT / "tieline_map.html").read_text(), height=760)


def limits_page():
    st.title("Method and limitations")
    readme = (ROOT / "README.md").read_text()
    m = re.search(r"## Limitations\n(.*?)(\n## |\Z)", readme, re.S)
    st.markdown("### Limitations\n" + (m.group(1) if m else ""))
    st.subheader("Pipeline")
    st.markdown(
        "`download → prepare → cost → sites → routing → validate → maps`, run with "
        "`python run_pipeline.py` (about 2 minutes on cached data). Routing uses scikit-image "
        "`MCP_Geometric` with 30 m sampling, one run from all substations at once."
    )


pg = st.navigation([
    st.Page(overview, title="Overview", icon=":material/home:", default=True),
    st.Page(map_page, title="Interactive map", icon=":material/map:", url_path="map"),
    st.Page(explorer_page, title="Site explorer", icon=":material/location_on:", url_path="explorer"),
    st.Page(routes_page, title="Routes vs straight lines", icon=":material/route:", url_path="routes"),
    st.Page(cost_page, title="Cost model", icon=":material/payments:", url_path="cost"),
    st.Page(sensitivity_page, title="Sensitivity", icon=":material/tune:", url_path="sensitivity"),
    st.Page(validation_page, title="Validation", icon=":material/fact_check:", url_path="validation"),
    st.Page(data_page, title="Study area and data", icon=":material/database:", url_path="data"),
    st.Page(limits_page, title="Limitations", icon=":material/info:", url_path="limitations"),
])
with st.sidebar:
    st.caption("TieLine · San Luis Valley, Colorado\n\nAll costs rest on assumed multipliers (see Cost model).")
pg.run()
