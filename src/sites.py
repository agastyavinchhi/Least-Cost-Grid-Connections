"""Stage 4: route endpoints (substations) and start points (existing + candidate sites)."""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio import features
from shapely.geometry import Point

from .common import PATHS, get_logger, load_config, val
from .prepare import Grid, read_raster

log = get_logger("sites")


def snap_to_passable(rows, cols, passable: np.ndarray, max_radius: int = 300):
    """Move each (row, col) to the nearest passable cell (Euclidean, in cells)."""
    H, W = passable.shape
    out_r, out_c, dist = [], [], []
    for r, c in zip(np.asarray(rows), np.asarray(cols)):
        r, c = int(np.clip(r, 0, H - 1)), int(np.clip(c, 0, W - 1))
        if passable[r, c]:
            out_r.append(r), out_c.append(c), dist.append(0.0)
            continue
        found = False
        for rad in (5, 20, 60, max_radius):
            r0, r1, c0, c1 = max(r - rad, 0), min(r + rad + 1, H), max(c - rad, 0), min(c + rad + 1, W)
            rr, cc = np.nonzero(passable[r0:r1, c0:c1])
            if len(rr):
                d = np.hypot(rr + r0 - r, cc + c0 - c)
                i = int(np.argmin(d))
                if d[i] <= rad:  # nearest within the square is only exact inside the circle
                    out_r.append(rr[i] + r0), out_c.append(cc[i] + c0), dist.append(float(d[i]))
                    found = True
                    break
        if not found:
            out_r.append(-1), out_c.append(-1), dist.append(np.nan)
    return np.array(out_r), np.array(out_c), np.array(dist)


def _snapped_gdf(df: pd.DataFrame, geoms, grid: Grid, passable: np.ndarray, crs) -> gpd.GeoDataFrame:
    x = np.array([g.x for g in geoms])
    y = np.array([g.y for g in geoms])
    r, c = grid.rowcol(x, y)
    sr, sc, d = snap_to_passable(r, c, passable)
    sx, sy = grid.xy(sr, sc)
    df = df.copy()
    df["row"], df["col"], df["snap_m"] = sr, sc, d * grid.res
    df["orig_x"], df["orig_y"] = x, y
    g = gpd.GeoDataFrame(df, geometry=[Point(a, b) for a, b in zip(sx, sy)], crs=crs)
    bad = g.row < 0
    if bad.any():
        log.warning("%d points could not be snapped to a passable cell and are dropped", bad.sum())
    return g[~bad].reset_index(drop=True)


def prepare_substations(cfg, grid, passable, crs) -> gpd.GeoDataFrame:
    subs = gpd.read_file(PATHS.processed / "substations_all.gpkg")
    kv_min = float(val(cfg["osm"]["min_substation_kv"]))
    missing = subs[subs.max_kv.isna()]
    missing.drop(columns="geometry").assign(
        x=missing.geometry.centroid.x, y=missing.geometry.centroid.y
    ).to_csv(PATHS.outputs / "substations_missing_voltage.csv", index=False)
    low = subs[subs.max_kv < kv_min]
    excl = cfg["osm"].get("exclude_substation_types", [])
    plant = (subs.max_kv >= kv_min) & subs.substation.isin(excl)
    keep = subs[(subs.max_kv >= kv_min) & ~plant].reset_index(drop=True)
    log.info("substations: %d in study area; kept %d (>= %.0f kV); dropped %d below; %d plant-owned "
             "(substation=%s) excluded; %d missing voltage (excluded, listed in "
             "outputs/substations_missing_voltage.csv)",
             len(subs), len(keep), kv_min, len(low), plant.sum(), "/".join(excl), len(missing))
    if keep.empty:
        raise RuntimeError("No substations >= threshold voltage in the study area")
    df = keep.drop(columns="geometry")
    df.insert(0, "sub_id", [f"S{i:02d}" for i in range(len(df))])
    g = _snapped_gdf(df, keep.geometry.centroid, grid, passable, crs)
    g["polygon_wkt"] = keep.geometry.to_wkt().values[: len(g)]
    return g


def prepare_existing(cfg, grid, passable, crs) -> gpd.GeoDataFrame:
    pv = gpd.read_file(PATHS.processed / "uspvdb.gpkg")
    name_col = next((c for c in ("p_name", "name") if c in pv.columns), None)
    id_col = next((c for c in ("case_id", "eia_id") if c in pv.columns), None)
    df = pd.DataFrame({
        "site_id": [f"E{i:02d}" for i in range(len(pv))],
        "group": "existing",
        "name": pv[name_col].values if name_col else None,
        "uspvdb_id": pv[id_col].values if id_col else None,
        "cap_ac_mw": pv["p_cap_ac"].values if "p_cap_ac" in pv.columns else np.nan,
        "year": pv["p_year"].values if "p_year" in pv.columns else np.nan,
    })
    g = _snapped_gdf(df, pv.geometry.centroid, grid, passable, crs)
    log.info("existing sites: %d USPVDB facilities", len(g))
    return g


def prepare_candidates(cfg, grid, passable, crs, counties, existing_polys) -> gpd.GeoDataFrame:
    c = cfg["candidates"]
    slope = read_raster(PATHS.processed / "slope_pct.tif")
    nlcd = read_raster(PATHS.processed / "nlcd.tif")
    gap = read_raster(PATHS.processed / "gap.tif")
    in_cty = features.rasterize([(counties.union_all(), 1)], out_shape=grid.shape,
                                transform=grid.transform, dtype="uint8").astype(bool)
    step = int(round(c["spacing_m"] / grid.res))
    rr, cc = np.mgrid[step // 2: grid.height: step, step // 2: grid.width: step]
    rr, cc = rr.ravel(), cc.ravel()
    ok = (in_cty[rr, cc] & (slope[rr, cc] < c["max_slope_pct"]) & np.isin(nlcd[rr, cc], c["allowed_nlcd"])
          & ~np.isin(gap[rr, cc], c["excluded_gap"]) & passable[rr, cc])
    rr, cc = rr[ok], cc[ok]
    x, y = grid.xy(rr, cc)
    pts = gpd.GeoSeries([Point(a, b) for a, b in zip(x, y)], crs=crs)
    far = pts.distance(existing_polys.union_all()) > c["min_distance_from_uspvdb_m"]
    rr, cc, pts = rr[far.values], cc[far.values], pts[far.values].reset_index(drop=True)
    log.info("candidate grid: %d points at %d m spacing pass all filters", len(pts), c["spacing_m"])
    rng = np.random.default_rng(c["seed"])
    n = min(c["n_sites"], len(pts))
    pick = np.sort(rng.choice(len(pts), size=n, replace=False))
    df = pd.DataFrame({"site_id": [f"C{i:02d}" for i in range(n)], "group": "candidate", "name": None,
                       "row": rr[pick], "col": cc[pick], "snap_m": 0.0})
    g = gpd.GeoDataFrame(df, geometry=pts.iloc[pick].values, crs=crs)
    g["orig_x"], g["orig_y"] = g.geometry.x, g.geometry.y
    log.info("candidate sites: %d selected with seed %d", n, c["seed"])
    return g


def run(cfg: dict | None = None):
    cfg = cfg or load_config()
    crs = cfg["study_area"]["crs"]
    grid = Grid.from_file(PATHS.processed / "dem.tif")
    with __import__("rasterio").open(PATHS.processed / "cost.tif") as s:
        passable = np.isfinite(s.read(1))
    counties = gpd.read_file(PATHS.processed / "counties.gpkg")
    subs = prepare_substations(cfg, grid, passable, crs)
    existing = prepare_existing(cfg, grid, passable, crs)
    pv = gpd.read_file(PATHS.processed / "uspvdb.gpkg")
    cands = prepare_candidates(cfg, grid, passable, crs, counties, pv)
    sites = pd.concat([existing, cands], ignore_index=True)
    sites = gpd.GeoDataFrame(sites, geometry="geometry", crs=crs)
    subs.to_file(PATHS.processed / "substations.gpkg", driver="GPKG")
    sites.to_file(PATHS.processed / "sites.gpkg", driver="GPKG")
    log.info("snap distances: substations max %.0f m, sites max %.0f m",
             subs.snap_m.max(), sites.snap_m.max())
    from .maps import plot_sites_on_cost
    plot_sites_on_cost(cfg)
    return subs, sites


if __name__ == "__main__":
    run()
