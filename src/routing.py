"""Stage 5: least-cost routing, comparison with straight lines, sensitivity check.

One MCP_Geometric run with every substation as a source gives a cumulative cost
surface. Tracing back from a site gives its cheapest route and the substation
that route reaches.
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from shapely.geometry import LineString
from skimage.graph import MCP_Geometric

from .common import PATHS, base_cost_per_m, get_logger, load_config
from .prepare import Grid, read_raster

log = get_logger("routing")


# ----------------------------------------------------------------- core routing
def least_cost_routes(cost: np.ndarray, src_rc: np.ndarray, dst_rc: np.ndarray, res: float,
                      fully_connected: bool = True):
    """Route every destination to its cheapest source.

    cost: $/m per cell, +inf for impassable. src_rc / dst_rc: (n, 2) arrays of
    (row, col). Returns a list of dicts with path (list of (r, c), source first),
    source index, accumulated cost and path length in metres.
    """
    mcp = MCP_Geometric(cost, fully_connected=fully_connected, sampling=(res, res))
    cum, _ = mcp.find_costs([tuple(map(int, p)) for p in src_rc])
    src_index = {tuple(map(int, p)): i for i, p in enumerate(src_rc)}
    out = []
    for r, c in dst_rc:
        r, c = int(r), int(c)
        total = float(cum[r, c])
        if not np.isfinite(total):
            out.append(dict(path=None, src=None, cost=np.inf, length_m=np.nan))
            continue
        path = np.asarray(mcp.traceback((r, c)))
        src = src_index.get(tuple(path[0]))
        steps = np.diff(path, axis=0)
        length = float(np.hypot(steps[:, 0], steps[:, 1]).sum() * res)
        out.append(dict(path=path, src=src, cost=total, length_m=length))
    return out


def path_to_line(path: np.ndarray, grid: Grid) -> LineString:
    x, y = grid.xy(path[:, 0], path[:, 1])
    coords = list(zip(x[::-1], y[::-1]))  # site -> substation
    if len(coords) == 1:
        coords = coords * 2
    return LineString(coords)


# ----------------------------------------------------------------- metrics
def site_metrics(sites: gpd.GeoDataFrame, subs: gpd.GeoDataFrame, routes: list, base_per_m: float):
    """Section 5.4 metrics, one row per site."""
    sx, sy = sites.geometry.x.values, sites.geometry.y.values
    bx, by = subs.geometry.x.values, subs.geometry.y.values
    d = np.hypot(sx[:, None] - bx[None, :], sy[:, None] - by[None, :])  # metres
    nearest = d.argmin(axis=1)
    rows = []
    for i, rt in enumerate(routes):
        s = rt["src"]
        row = dict(site_id=sites.site_id.iloc[i], group=sites.group.iloc[i], name=sites.name.iloc[i],
                   nearest_substation=subs.sub_id.iloc[nearest[i]],
                   nearest_substation_km=d[i, nearest[i]] / 1000)
        if s is None:
            row.update(route_substation=None, straight_line_km=np.nan, route_km=np.nan, detour_ratio=np.nan,
                       naive_cost=np.nan, least_cost=np.nan, cost_ratio=np.nan, different_substation=None)
        else:
            sl = d[i, s] / 1000
            naive = d[i, s] * base_per_m
            row.update(route_substation=subs.sub_id.iloc[s], straight_line_km=sl, route_km=rt["length_m"] / 1000,
                       detour_ratio=(rt["length_m"] / 1000) / sl if sl > 0 else np.nan,
                       naive_cost=naive, least_cost=rt["cost"],
                       cost_ratio=rt["cost"] / naive if naive > 0 else np.nan,
                       different_substation=bool(s != nearest[i]))
        rows.append(row)
    return pd.DataFrame(rows)


def add_ranks(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ("naive_rank", "least_rank", "rank_change"):
        df[col] = np.nan
    for g, sub in df.groupby("group"):
        ok = sub.least_cost.notna()
        df.loc[sub.index[ok], "naive_rank"] = sub.loc[ok, "naive_cost"].rank(method="min")
        df.loc[sub.index[ok], "least_rank"] = sub.loc[ok, "least_cost"].rank(method="min")
    df["rank_change"] = df.least_rank - df.naive_rank
    return df


# ----------------------------------------------------------------- explanations
def explain_site(row, site_geom, route_geom, subs, padus_blocked, reason, nlcd, slope, gap, grid) -> str:
    """One-line plain-language explanation of why a site's rank moved."""
    parts = []
    near = subs.set_index("sub_id").loc[row.nearest_substation]
    straight = LineString([site_geom.coords[0], near.geometry.coords[0]])
    # blocked land on the straight line to the nearest substation
    pts = [straight.interpolate(t, normalized=True) for t in np.linspace(0, 1, 200)]
    r, c = grid.rowcol([p.x for p in pts], [p.y for p in pts])
    rs = reason[np.clip(r, 0, grid.height - 1), np.clip(c, 0, grid.width - 1)]
    names = padus_blocked[padus_blocked.intersects(straight)]
    if len(names):
        inter = names.geometry.intersection(straight).length
        top = names.assign(L=inter.values).sort_values("L", ascending=False).Unit_Nm.dropna().unique()[:2]
        if len(top):
            parts.append("straight line to nearest substation crosses " + " and ".join(top) + " (blocked)")
    if not parts and (rs & 2).mean() > 0.02:
        parts.append("straight line to nearest substation crosses mountain slopes over 25% (blocked)")
    if not parts and (rs & 1).mean() > 0.02:
        parts.append("straight line crosses open water (blocked)")
    if row.different_substation:
        rt = subs.set_index("sub_id").loc[row.route_substation]
        nm = rt["name"] if isinstance(rt["name"], str) else row.route_substation
        parts.append(f"cheapest connection is {nm} ({rt.max_kv:.0f} kV), not the nearest substation")
    # terrain along the route
    if route_geom is not None:
        L = route_geom.length
        rp = [route_geom.interpolate(t) for t in np.arange(0, L, 90)]
        rr, rc = grid.rowcol([p.x for p in rp], [p.y for p in rp])
        sl, lc, gp = slope[rr, rc], nlcd[rr, rc], gap[rr, rc]
        terr = []
        if (sl >= 10).mean() > 0.15:
            terr.append(f"{100 * (sl >= 10).mean():.0f}% of route on 10-25% slopes")
        if np.isin(lc, [41, 42, 43]).mean() > 0.15:
            terr.append(f"{100 * np.isin(lc, [41, 42, 43]).mean():.0f}% through forest")
        if (gp == 3).mean() > 0.15:
            terr.append(f"{100 * (gp == 3).mean():.0f}% on GAP 3 public land")
        if terr:
            parts.append(", ".join(terr))
    if row.detour_ratio and row.detour_ratio > 1.3:
        parts.append(f"route is {row.detour_ratio:.2f}x the straight line")
    if not parts:
        parts.append("easy terrain and road corridors make the route cheaper than its distance suggests"
                     if row.cost_ratio < 1 else "moderately harder terrain than the straight line assumes")
    return "; ".join(parts)


# ----------------------------------------------------------------- run
def load_inputs():
    P = PATHS.processed
    with __import__("rasterio").open(P / "cost.tif") as s:
        cost = s.read(1).astype("float64")
    grid = Grid.from_file(P / "cost.tif")
    subs = gpd.read_file(P / "substations.gpkg")
    sites = gpd.read_file(P / "sites.gpkg")
    return cost, grid, subs, sites


def route_scenario(cost, grid, subs, sites, cfg):
    routes = least_cost_routes(cost, subs[["row", "col"]].values, sites[["row", "col"]].values, grid.res,
                               cfg["routing"]["fully_connected"])
    return routes, site_metrics(sites, subs, routes, base_cost_per_m(cfg))


def summarise(df: pd.DataFrame) -> str:
    lines = ["# Routing summary", "",
             "Generated by `src/routing.py`. Costs use the assumed base cost in `config/costs.yaml`; "
             "ratios and ranks do not depend on it.", ""]
    for g, sub in df.groupby("group"):
        ok = sub.dropna(subset=["least_cost"])
        lines += [f"## {g.capitalize()} sites (n = {len(sub)}, routed = {len(ok)})", ""]
        desc = ok[["detour_ratio", "cost_ratio", "straight_line_km", "route_km"]].describe(
            percentiles=[.1, .25, .5, .75, .9]).T
        lines += [desc.round(3).to_markdown(), ""]
        lines.append(f"- Cheapest substation differs from nearest: **{int(ok.different_substation.sum())} of {len(ok)}**")
        if len(ok) >= 3:
            rho, p = spearmanr(ok.naive_cost, ok.least_cost)
            lines.append(f"- Spearman rank correlation, naive_cost vs least_cost: **{rho:.3f}** (p = {p:.3g})")
        moved = ok[ok.rank_change != 0]
        top = moved.reindex(moved.rank_change.abs().sort_values(ascending=False).index).head(5)
        if top.empty:
            lines += ["", "No site changes rank between naive and least-cost ordering."]
        else:
            lines += ["", "Largest rank changes (rank 1 = cheapest):", "",
                      "| site | naive rank | least-cost rank | change | why |", "|---|---|---|---|---|"]
        for _, r in top.iterrows():
            nm = r["name"] if isinstance(r["name"], str) else ""
            lines.append(f"| {r.site_id} {nm} | {r.naive_rank:.0f} | {r.least_rank:.0f} | "
                         f"{r.rank_change:+.0f} | {r.explanation} |")
        diff = ok[ok.different_substation.astype(bool)]
        if len(diff):
            lines += ["", "Sites whose cheapest substation is not the nearest:", ""]
            lines += [f"- {r.site_id}: nearest {r.nearest_substation} ({r.nearest_substation_km:.1f} km), "
                      f"cheapest {r.route_substation}; {r.explanation}" for _, r in diff.iterrows()]
        lines.append("")
    return "\n".join(lines)


def sensitivity(cfg, grid, subs, sites, base_df) -> pd.DataFrame:
    from .cost import build_cost, load_layers
    L = load_layers()
    out = base_df[["site_id", "group", "route_substation", "least_rank"]].rename(
        columns={"route_substation": "base_substation", "least_rank": "base_rank"})
    for label, factor in (("low", cfg["sensitivity"]["low_factor"]), ("high", cfg["sensitivity"]["high_factor"])):
        cost, _ = build_cost(cfg=cfg, factor=factor, **L)
        log.info("sensitivity '%s' (factor %.2f): routing", label, factor)
        _, df = route_scenario(cost, grid, subs, sites, cfg)
        df = add_ranks(df)
        out[f"{label}_substation"] = df.route_substation.values
        out[f"{label}_rank"] = df.least_rank.values
        out[f"{label}_same_substation"] = out.base_substation == out[f"{label}_substation"]
        out[f"{label}_same_rank"] = out.base_rank == out[f"{label}_rank"]
        del cost
    for label in ("low", "high"):
        log.info("sensitivity %s: same substation %d/%d, same rank %d/%d", label,
                 out[f"{label}_same_substation"].sum(), len(out), out[f"{label}_same_rank"].sum(), len(out))
    return out


def run(cfg: dict | None = None, do_sensitivity: bool = True):
    cfg = cfg or load_config()
    cost, grid, subs, sites = load_inputs()
    log.info("routing %d sites to %d substations on %d x %d grid", len(sites), len(subs), *grid.shape)
    routes, df = route_scenario(cost, grid, subs, sites, cfg)
    del cost
    unreached = df.least_cost.isna().sum()
    if unreached:
        log.warning("%d sites could not reach any substation", unreached)
    df = add_ranks(df)

    route_geoms = [path_to_line(r["path"], grid) if r["path"] is not None else None for r in routes]
    reason = read_raster(PATHS.processed / "blocked_reason.tif")
    nlcd = read_raster(PATHS.processed / "nlcd.tif")
    slope = read_raster(PATHS.processed / "slope_pct.tif")
    gap = read_raster(PATHS.processed / "gap.tif")
    pad = gpd.read_file(PATHS.processed / "padus.gpkg")
    pad_blocked = pad[pad.gap.isin([1, 2])]
    df["explanation"] = [
        explain_site(r, sites.geometry.iloc[i], route_geoms[i], subs, pad_blocked, reason, nlcd, slope, gap, grid)
        if pd.notna(r.least_cost) else "no passable route"
        for i, r in df.iterrows()]
    df.to_csv(PATHS.outputs / "site_results.csv", index=False)

    sub_xy = subs.set_index("sub_id").geometry
    lines = []
    for i, r in df.iterrows():
        site_pt = sites.geometry.iloc[i]
        if route_geoms[i] is not None:
            lines.append(dict(site_id=r.site_id, group=r.group, kind="least_cost", geometry=route_geoms[i]))
            lines.append(dict(site_id=r.site_id, group=r.group, kind="straight_to_route_substation",
                              geometry=LineString([site_pt, sub_xy[r.route_substation]])))
        lines.append(dict(site_id=r.site_id, group=r.group, kind="straight_to_nearest",
                          geometry=LineString([site_pt, sub_xy[r.nearest_substation]])))
    gpd.GeoDataFrame(lines, crs=sites.crs).to_file(PATHS.processed / "routes.gpkg", driver="GPKG")

    (PATHS.outputs / "routing_summary.md").write_text(summarise(df))
    log.info("wrote outputs/site_results.csv and outputs/routing_summary.md")
    for g, sub in df.groupby("group"):
        ok = sub.dropna(subset=["least_cost"])
        log.info("%s: median detour %.2f, median cost ratio %.2f, different substation %d/%d", g,
                 ok.detour_ratio.median(), ok.cost_ratio.median(), ok.different_substation.sum(), len(ok))

    if do_sensitivity:
        sens = sensitivity(cfg, grid, subs, sites, df)
        sens.to_csv(PATHS.outputs / "sensitivity.csv", index=False)
    return df


if __name__ == "__main__":
    run()
