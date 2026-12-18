"""Stage 6: compare predicted routes with the gen-tie lines that were actually built.

For each USPVDB facility, OSM power lines with an end point within 500 m of the
facility are followed through connected segments (shared OSM nodes) to the first
substation outside the facility's own zone. The traced line is the "actual
gen-tie". Ambiguous and failed matches are written to validation_review.csv and
excluded from the metrics.
"""
from __future__ import annotations

import json
import heapq
from collections import defaultdict

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point
from shapely.ops import linemerge, unary_union

from .common import PATHS, get_logger, load_config

log = get_logger("validate")


# ----------------------------------------------------------------- distance metrics
def sample_line(line, spacing: float):
    """Points every `spacing` metres along a line, always including both ends."""
    L = line.length
    if L == 0:
        return [Point(line.coords[0])]
    d = np.append(np.arange(0, L, spacing), L)
    return [line.interpolate(x) for x in d]


def deviation_metrics(pred, actual, spacing: float = 100.0, within: float = 250.0) -> dict:
    pts = sample_line(pred, spacing)
    dist = np.array([actual.distance(p) for p in pts])
    return dict(mean_deviation_m=float(dist.mean()), share_within=float((dist <= within).mean()),
                length_ratio=float(pred.length / actual.length) if actual.length > 0 else np.nan)


# ----------------------------------------------------------------- tracing
def merge_lines(geoms):
    u = unary_union(geoms)
    return linemerge(u) if u.geom_type == "MultiLineString" else u


class LineNetwork:
    def __init__(self, lines: gpd.GeoDataFrame):
        self.lines = lines.reset_index(drop=True)
        self.nodes = [json.loads(n) if isinstance(n, str) else list(n) for n in self.lines["nodes"]]
        self.by_node = defaultdict(set)
        for i, ns in enumerate(self.nodes):
            for n in ns:
                self.by_node[n].add(i)
        self.sindex = self.lines.sindex

    def neighbours(self, i):
        out = set()
        for n in self.nodes[i]:
            out |= self.by_node[n]
        out.discard(i)
        return out

    def start_ways(self, zone) -> list[int]:
        cand = self.sindex.query(zone, predicate="intersects")
        out = []
        for i in cand:
            g = self.lines.geometry.iloc[i]
            if zone.contains(Point(g.coords[0])) or zone.contains(Point(g.coords[-1])):
                out.append(int(i))
        return out

    def trace(self, start: int, targets: gpd.GeoDataFrame, max_len: float):
        """Follow connected ways outward from `start`, shortest line distance first
        (Dijkstra over ways), until one touches a target substation."""
        geoms = self.lines.geometry
        best = {start: geoms.iloc[start].length}
        parent = {start: None}
        heap = [(best[start], start)]
        done = set()
        while heap:
            d, i = heapq.heappop(heap)
            if i in done:
                continue
            done.add(i)
            g = geoms.iloc[i]
            hit = targets[targets.intersects(g)]
            if len(hit):
                chain, j = [], i
                while j is not None:
                    chain.append(j)
                    j = parent[j]
                # Pick the substation met first along this way: measure along the way
                # from the end we entered it (the end touching the previous way, or the
                # end inside the facility zone for the start way).
                a, b = Point(g.coords[0]), Point(g.coords[-1])
                if parent[i] is None:
                    entry = a if self.start_zone.distance(a) <= self.start_zone.distance(b) else b
                else:
                    prev = geoms.iloc[parent[i]]
                    entry = a if prev.distance(a) <= prev.distance(b) else b
                e = g.project(entry)
                d_along = hit.geometry.apply(lambda h: abs(g.project(h.centroid) - e))
                return chain[::-1], hit.assign(d=d_along).sort_values("d").iloc[0]
            for k in self.neighbours(i):
                nd = d + geoms.iloc[k].length
                if nd <= max_len and nd < best.get(k, np.inf):
                    best[k], parent[k] = nd, i
                    heapq.heappush(heap, (nd, k))
        return None, None


def match_facilities(cfg) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    v = cfg["validation"]
    P = PATHS.processed
    pv = gpd.read_file(P / "uspvdb.gpkg")
    sites = gpd.read_file(P / "sites.gpkg")
    existing = sites[sites.group == "existing"].reset_index(drop=True)
    lines = gpd.read_file(P / "power_lines.gpkg")
    subs_all = gpd.read_file(P / "substations_all.gpkg")
    net = LineNetwork(lines)
    rows, actual = [], []
    for i, fac in pv.iterrows():
        sid = existing.site_id.iloc[i]
        zone = fac.geometry.buffer(v["start_buffer_m"])
        net.start_zone = zone
        near = subs_all.intersects(fac.geometry.buffer(v["own_substation_m"]))
        own = subs_all.substation.eq("generation") | (near & ~subs_all.substation.isin(v["grid_substation_types"]))
        targets = subs_all[~own].copy()
        targets["geometry"] = targets.geometry.buffer(v["substation_touch_m"])
        starts = net.start_ways(zone)
        base = dict(site_id=sid, facility=existing.name.iloc[i], n_start_lines=len(starts),
                    start_line_ids=";".join(lines.osm_id.iloc[s] for s in starts))
        if not starts:
            rows.append(dict(base, matched_line_ids="", substation_reached=None, substation_name=None,
                             substation_kv=None, traced_km=np.nan, confidence="failed",
                             note="no OSM power line ends within 500 m"))
            continue
        traces = []
        for s in starts:
            chain, sub = net.trace(s, targets, v["max_trace_km"] * 1000)
            if chain is not None:
                geom = merge_lines([lines.geometry.iloc[c] for c in chain])
                traces.append((chain, sub, geom))
        if not traces:
            rows.append(dict(base, matched_line_ids="", substation_reached=None, substation_name=None,
                             substation_kv=None, traced_km=np.nan, confidence="failed",
                             note="connected lines reach no substation within limit"))
            continue
        reached = {t[1].osm_id for t in traces}
        chain, sub, geom = min(traces, key=lambda t: t[2].length)
        straight = fac.geometry.centroid.distance(sub.geometry.centroid)
        if len(reached) > 1:
            conf, note = "ambiguous", f"lines from the facility reach {len(reached)} different substations"
        elif geom.length > 3 * max(straight, 1):
            conf, note = "ambiguous", "traced line is over 3x the straight distance (likely a passing network line)"
        elif len(starts) == 1:
            conf, note = "high", "single line from facility to substation"
        else:
            conf, note = "medium", f"{len(starts)} lines from facility, all reach the same substation"
        rows.append(dict(base, matched_line_ids=";".join(lines.osm_id.iloc[c] for c in chain),
                         substation_reached=sub.osm_id, substation_name=sub["name"],
                         substation_kv=sub.max_kv, traced_km=geom.length / 1000, confidence=conf, note=note))
        actual.append(dict(site_id=sid, confidence=conf, substation_reached=sub.osm_id, geometry=geom))
    review = pd.DataFrame(rows)
    act = gpd.GeoDataFrame(actual, geometry="geometry", crs=lines.crs) if actual else \
        gpd.GeoDataFrame(columns=["site_id", "confidence", "substation_reached", "geometry"], crs=lines.crs)
    return review, act


def run(cfg: dict | None = None):
    cfg = cfg or load_config()
    v = cfg["validation"]
    review, actual = match_facilities(cfg)
    review.to_csv(PATHS.outputs / "validation_review.csv", index=False)
    actual.to_file(PATHS.processed / "actual_genties.gpkg", driver="GPKG")
    counts = review.confidence.value_counts().to_dict()
    log.info("validation matches: %s", counts)

    good = review[review.confidence.isin(["high", "medium"])]
    excluded = len(review) - len(good)
    subs = gpd.read_file(PATHS.processed / "substations.gpkg").set_index("sub_id")
    routes = gpd.read_file(PATHS.processed / "routes.gpkg")
    res = pd.read_csv(PATHS.outputs / "site_results.csv").set_index("site_id")
    out = []
    for _, r in good.iterrows():
        act = actual.set_index("site_id").geometry[r.site_id]
        rr = routes[routes.site_id == r.site_id].set_index("kind").geometry
        sr = res.loc[r.site_id]
        row = dict(site_id=r.site_id, facility=r.facility, actual_substation=r.substation_reached,
                   actual_substation_name=r.substation_name, actual_km=r.traced_km, confidence=r.confidence)
        for label, kind, sub_id in (("lc", "least_cost", sr.route_substation),
                                    ("sl", "straight_to_nearest", sr.nearest_substation)):
            if kind not in rr.index or pd.isna(sub_id):
                continue
            m = deviation_metrics(rr[kind], act, v["sample_spacing_m"], v["within_m"])
            row[f"{label}_substation"] = sub_id
            row[f"{label}_same_substation"] = subs.loc[sub_id, "osm_id"] == r.substation_reached
            row.update({f"{label}_{k}": x for k, x in m.items()})
        out.append(row)
    vr = pd.DataFrame(out)
    vr.to_csv(PATHS.outputs / "validation_results.csv", index=False)

    lines = ["# Validation summary", "",
             f"USPVDB facilities: {len(review)}. Match confidence: {counts}.",
             f"Used in metrics (high + medium): **{len(good)}**. Excluded (ambiguous or failed): **{excluded}**.", ""]
    if len(vr) < v["min_matches_for_metrics"]:
        lines.append(f"**Fewer than {v['min_matches_for_metrics']} facilities could be matched to a traced "
                     "gen-tie, so the validation is not statistically meaningful.** Per-facility numbers are "
                     "reported for transparency only.")
    if len(vr):
        lc_closer = (vr.lc_mean_deviation_m < vr.sl_mean_deviation_m).sum()
        lines += ["", "| metric | least-cost route | straight line to nearest |", "|---|---|---|",
                  f"| same substation as actual | {int(vr.lc_same_substation.sum())}/{len(vr)} | "
                  f"{int(vr.sl_same_substation.sum())}/{len(vr)} |",
                  f"| median mean deviation (m) | {vr.lc_mean_deviation_m.median():.0f} | {vr.sl_mean_deviation_m.median():.0f} |",
                  f"| median share within {v['within_m']} m | {vr.lc_share_within.median():.2f} | {vr.sl_share_within.median():.2f} |",
                  f"| median length ratio (pred/actual) | {vr.lc_length_ratio.median():.2f} | {vr.sl_length_ratio.median():.2f} |",
                  "", f"Least-cost route closer to the real line than the straight line (lower mean deviation): "
                  f"**{lc_closer} of {len(vr)}** facilities."]
        log.info("least-cost closer than straight line for %d of %d matched facilities", lc_closer, len(vr))
    (PATHS.outputs / "validation_summary.md").write_text("\n".join(lines) + "\n")
    return review, vr


if __name__ == "__main__":
    run()
