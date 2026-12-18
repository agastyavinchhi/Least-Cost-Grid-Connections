"""Stage 2: clip, reproject and rasterize every layer onto one 30 m grid.

The grid is the 3DEP DEM projected to EPSG:26913 at 30 m, covering the buffered
study area. Every other raster is resampled onto exactly that grid.

Outputs (data/processed/):
    dem.tif, slope_pct.tif, nlcd.tif, gap.tif, road_near.tif   (grid rasters)
    substations.gpkg, power_lines.gpkg, roads.gpkg, uspvdb.gpkg, padus.gpkg
"""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
from rasterio import features
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
from scipy import ndimage
from shapely.geometry import LineString, MultiPoint, Point, Polygon

from .common import PATHS, get_logger, load_config, val

log = get_logger("prepare")


# ----------------------------------------------------------------- voltage tags
def parse_voltage(raw) -> float | None:
    """Parse an OSM `voltage` tag (volts, ';'-separated) and return the maximum.

    '230000;115000' -> 230000.0; '' / None / 'medium' -> None.
    """
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    vals = []
    for part in str(raw).replace(",", ";").split(";"):
        part = part.strip().lower().replace(" ", "")
        if not part:
            continue
        mult = 1.0
        if part.endswith("kv"):
            part, mult = part[:-2], 1000.0
        elif part.endswith("v"):
            part = part[:-1]
        try:
            vals.append(float(part) * mult)
        except ValueError:
            continue
    return max(vals) if vals else None


# --------------------------------------------------------------------------- grid
class Grid:
    def __init__(self, transform, width, height, crs):
        self.transform, self.width, self.height, self.crs = transform, width, height, crs

    @property
    def shape(self):
        return (self.height, self.width)

    @property
    def res(self) -> float:
        return self.transform.a

    def profile(self, dtype, nodata=None):
        return dict(driver="GTiff", dtype=dtype, count=1, width=self.width, height=self.height,
                    crs=self.crs, transform=self.transform, nodata=nodata, compress="deflate",
                    tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")

    def rowcol(self, x, y):
        inv = ~self.transform
        c, r = inv * (np.asarray(x), np.asarray(y))
        return np.floor(r).astype(int), np.floor(c).astype(int)

    def xy(self, r, c):
        x, y = self.transform * (np.asarray(c) + 0.5, np.asarray(r) + 0.5)
        return x, y

    @classmethod
    def from_area(cls, area: gpd.GeoDataFrame, res: float) -> "Grid":
        minx, miny, maxx, maxy = area.total_bounds
        minx, miny = np.floor(minx / res) * res, np.floor(miny / res) * res
        maxx, maxy = np.ceil(maxx / res) * res, np.ceil(maxy / res) * res
        w, h = int(round((maxx - minx) / res)), int(round((maxy - miny) / res))
        return cls(from_origin(minx, maxy, res, res), w, h, area.crs.to_wkt())

    @classmethod
    def from_file(cls, path: Path) -> "Grid":
        with rasterio.open(path) as s:
            return cls(s.transform, s.width, s.height, s.crs)


def write_raster(path: Path, arr: np.ndarray, grid: Grid, nodata=None) -> None:
    with rasterio.open(path, "w", **grid.profile(arr.dtype.name, nodata)) as d:
        d.write(arr, 1)


def read_raster(path: Path) -> np.ndarray:
    with rasterio.open(path) as s:
        return s.read(1)


def warp_to_grid(src_path: Path, grid: Grid, resampling, dtype, dst_nodata) -> np.ndarray:
    out = np.full(grid.shape, dst_nodata, dtype=dtype)
    with rasterio.open(src_path) as s:
        reproject(rasterio.band(s, 1), out, dst_transform=grid.transform, dst_crs=grid.crs,
                  resampling=resampling, dst_nodata=dst_nodata, num_threads=4)
    return out


# -------------------------------------------------------------------------- slope
def slope_percent(dem: np.ndarray, res: float) -> np.ndarray:
    """Slope in percent (rise/run * 100) from central differences."""
    dz_dy, dz_dx = np.gradient(dem.astype("float64"), res, res)
    return (np.hypot(dz_dx, dz_dy) * 100.0).astype("float32")


# ---------------------------------------------------------------------------- OSM
def _elem_geometry(e: dict):
    t = e["type"]
    if t == "node":
        return Point(e["lon"], e["lat"])
    if t == "way":
        pts = [(p["lon"], p["lat"]) for p in e.get("geometry", []) if p]
        if len(pts) >= 4 and pts[0] == pts[-1]:
            return Polygon(pts)
        return LineString(pts) if len(pts) >= 2 else (Point(pts[0]) if pts else None)
    if t == "relation":
        pts = [(p["lon"], p["lat"]) for m in e.get("members", []) for p in (m.get("geometry") or []) if p]
        if not pts and "bounds" in e:
            b = e["bounds"]
            pts = [(b["minlon"], b["minlat"]), (b["maxlon"], b["maxlat"])]
        return MultiPoint(pts).convex_hull if pts else None
    return None


def load_osm(name: str) -> list[dict]:
    return json.loads((PATHS.raw / f"osm_{name}.json").read_text())["elements"]


def osm_substations(crs) -> gpd.GeoDataFrame:
    rows = []
    for e in load_osm("substations"):
        g = _elem_geometry(e)
        if g is None:
            continue
        tags = e.get("tags", {})
        rows.append(dict(osm_id=f"{e['type'][0]}{e['id']}", name=tags.get("name"),
                         operator=tags.get("operator"), substation=tags.get("substation"),
                         voltage_raw=tags.get("voltage"), max_v=parse_voltage(tags.get("voltage")),
                         geometry=g))
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=4326).to_crs(crs)
    gdf["max_kv"] = gdf["max_v"] / 1000.0
    return gdf


def osm_lines(crs) -> gpd.GeoDataFrame:
    rows = []
    for e in load_osm("power_lines"):
        g = _elem_geometry(e)
        if g is None or g.geom_type != "LineString":
            if g is not None and g.geom_type == "Polygon":
                g = LineString(g.exterior.coords)
            else:
                continue
        tags = e.get("tags", {})
        rows.append(dict(osm_id=f"w{e['id']}", name=tags.get("name"), operator=tags.get("operator"),
                         voltage_raw=tags.get("voltage"), max_v=parse_voltage(tags.get("voltage")),
                         nodes=json.dumps(e.get("nodes", [])), geometry=g))
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=4326).to_crs(crs)
    gdf["max_kv"] = gdf["max_v"] / 1000.0
    return gdf


def osm_roads(crs) -> gpd.GeoDataFrame:
    rows = []
    for e in load_osm("roads"):
        g = _elem_geometry(e)
        if g is None:
            continue
        if g.geom_type == "Polygon":
            g = LineString(g.exterior.coords)
        rows.append(dict(osm_id=f"w{e['id']}", highway=e.get("tags", {}).get("highway"), geometry=g))
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=4326).to_crs(crs)


# ------------------------------------------------------------------------- PAD-US
def read_padus(cfg: dict, area: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    pad = gpd.read_file(PATHS.raw / "padus_gap_status.geojson").to_crs(area.crs)
    pad = pad[pad.intersects(area.geometry.iloc[0])]
    keep = cfg["sources"]["padus"]["keep_feature_classes"]
    dropped = (~pad.FeatClass.isin(keep)).sum()
    pad = pad[pad.FeatClass.isin(keep)].copy()
    pad["gap"] = pd.to_numeric(pad.GAP_Sts, errors="coerce").fillna(4).astype(int)
    pad = pad[pad.geometry.notna() & ~pad.geometry.is_empty]
    pad["geometry"] = pad.geometry.make_valid()
    pad = pad[["FeatClass", "Category", "Unit_Nm", "GAP_Sts", "MngNm_Desc", "DesTp_Desc", "gap", "geometry"]]
    log.info("PAD-US: kept %d features in study area (dropped %d Proclamation); GAP counts: %s",
             len(pad), dropped, pad.gap.value_counts().sort_index().to_dict())
    return gpd.GeoDataFrame(pad, geometry="geometry", crs=area.crs)


def rasterize_gap(pad: gpd.GeoDataFrame, grid: Grid) -> np.ndarray:
    """Per cell, the most protective (lowest) GAP status; 0 = not protected."""
    out = np.zeros(grid.shape, dtype="uint8")
    for gap in (4, 3, 2, 1):  # lowest written last, so it wins
        sub = pad[pad.gap == gap]
        if len(sub):
            features.rasterize(((g, gap) for g in sub.geometry), out=out, transform=grid.transform)
    return out


# ------------------------------------------------------------------------- USPVDB
def read_uspvdb(counties: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    z = next(PATHS.raw.glob("uspvdb_*.zip"))
    layers = pyogrio.list_layers(f"zip://{z}")
    poly_layers = [l for l, t in layers if t and "Polygon" in t]
    if not poly_layers:
        raise RuntimeError(f"No polygon layer in {z}: {layers}")
    g = gpd.read_file(f"zip://{z}", layer=poly_layers[0])
    log.info("USPVDB: %d facilities nationally (layer %s)", len(g), poly_layers[0])
    g = g.to_crs(counties.crs)
    inside = g.representative_point().within(counties.union_all())
    g = g[inside].reset_index(drop=True)
    log.info("USPVDB: %d facilities inside the six counties", len(g))
    return g


# ------------------------------------------------------------------------- roads
def road_near_mask(roads: gpd.GeoDataFrame, grid: Grid, buffer_m: float) -> np.ndarray:
    on = features.rasterize(((g, 1) for g in roads.geometry), out_shape=grid.shape,
                            transform=grid.transform, all_touched=True, dtype="uint8")
    if not on.any():
        return on
    dist = ndimage.distance_transform_edt(on == 0) * grid.res
    return (dist <= buffer_m).astype("uint8")


# ---------------------------------------------------------------------------- run
def run(cfg: dict | None = None) -> None:
    cfg = cfg or load_config()
    P = PATHS.ensure()
    crs = cfg["study_area"]["crs"]
    res = float(cfg["study_area"]["resolution_m"])
    counties = gpd.read_file(P.processed / "counties.gpkg")
    area = gpd.read_file(P.processed / "study_area.gpkg")

    grid = Grid.from_area(area, res)
    log.info("grid: %d x %d cells at %.0f m (%.1f M cells)", grid.width, grid.height, res,
             grid.width * grid.height / 1e6)
    inside = features.rasterize([(area.geometry.iloc[0], 1)], out_shape=grid.shape,
                                transform=grid.transform, dtype="uint8")
    write_raster(P.processed / "study_mask.tif", inside, grid)

    dem = warp_to_grid(P.raw / "dem_3dep_1as.tif", grid, Resampling.bilinear, "float32", -9999.0)
    nod = dem == -9999.0
    if nod[inside == 1].any():
        raise RuntimeError(f"DEM has {nod[inside == 1].sum()} nodata cells inside the study area")
    write_raster(P.processed / "dem.tif", dem, grid, -9999.0)
    slope = slope_percent(dem, res)
    slope[nod] = np.nan
    write_raster(P.processed / "slope_pct.tif", slope, grid)
    log.info("slope: median %.1f%%, >25%% on %.1f%% of cells", np.nanmedian(slope),
             100 * np.nanmean(slope > 25))

    nlcd = warp_to_grid(P.raw / "nlcd_2024_clip.tif", grid, Resampling.nearest, "uint8", 250)
    write_raster(P.processed / "nlcd.tif", nlcd, grid, 250)
    cls, cnt = np.unique(nlcd[inside == 1], return_counts=True)
    log.info("NLCD classes in study area: %s", dict(zip(cls.tolist(), cnt.tolist())))

    pad = read_padus(cfg, area)
    pad.to_file(P.processed / "padus.gpkg", driver="GPKG")
    gap = rasterize_gap(pad, grid)
    write_raster(P.processed / "gap.tif", gap, grid)

    roads = osm_roads(crs)
    roads = roads[roads.highway.isin(cfg["cost"]["roads"]["highway_values"])]
    roads.to_file(P.processed / "roads.gpkg", driver="GPKG")
    near = road_near_mask(roads, grid, float(val(cfg["cost"]["roads"]["buffer_m"])))
    write_raster(P.processed / "road_near.tif", near, grid)
    log.info("roads: %d ways; %.1f%% of cells within %s m", len(roads), 100 * near[inside == 1].mean(),
             val(cfg["cost"]["roads"]["buffer_m"]))

    subs = osm_substations(crs)
    subs = subs[subs.intersects(area.geometry.iloc[0])].reset_index(drop=True)
    subs.to_file(P.processed / "substations_all.gpkg", driver="GPKG")
    lines = osm_lines(crs)
    lines.to_file(P.processed / "power_lines.gpkg", driver="GPKG")
    log.info("OSM: %d substations in study area (%d missing voltage); %d power lines (%d missing voltage)",
             len(subs), subs.max_v.isna().sum(), len(lines), lines.max_v.isna().sum())

    pv = read_uspvdb(counties)
    pv.to_file(P.processed / "uspvdb.gpkg", driver="GPKG")

    from .maps import plot_layers
    plot_layers(cfg)


if __name__ == "__main__":
    run()
