"""Static (matplotlib) and interactive (Folium) maps.

Static maps are drawn in the analysis CRS (EPSG:26913) on a hillshade computed
from the 3DEP DEM, with a latitude/longitude graticule, scale bar, north arrow,
locator inset and collision-checked labels (counties, towns, protected areas,
substations, sites). Every layer comes from the project's own sources; OSM place
names are used only as labels.
"""
from __future__ import annotations

import json
import textwrap
from functools import lru_cache

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402
from pyproj import Transformer  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402
from rasterio.windows import from_bounds  # noqa: E402
from shapely.geometry import Point, box  # noqa: E402

from .common import PATHS, base_cost_per_m, get_logger  # noqa: E402

log = get_logger("maps")

HALO = [pe.withStroke(linewidth=2.6, foreground="white")]
NLCD_COLORS = {11: "#466b9f", 12: "#d1def8", 21: "#dec5c5", 22: "#d99282", 23: "#eb0000", 24: "#ab0000",
               31: "#b3ac9f", 41: "#68ab5f", 42: "#1c5f2c", 43: "#b5c58f", 52: "#ccb879", 71: "#dfdfc2",
               81: "#dcd939", 82: "#ab6c28", 90: "#b8d9eb", 95: "#6c9fb8"}
NLCD_NAMES = {11: "Open water", 12: "Ice/snow", 21: "Developed, open", 22: "Developed, low", 23: "Developed, med",
              24: "Developed, high", 31: "Barren", 41: "Deciduous forest", 42: "Evergreen forest",
              43: "Mixed forest", 52: "Shrub/scrub", 71: "Grassland", 81: "Pasture/hay", 82: "Cultivated crops",
              90: "Woody wetland", 95: "Herbaceous wetland"}
BLOCK_COLORS = {4: (0.17, 0.17, 0.55, 0.62), 2: (0.30, 0.30, 0.30, 0.55), 1: (0.10, 0.45, 0.90, 0.9)}
MAJOR_ROADS = ["motorway", "trunk", "primary", "secondary"]
# Refuges and the national park are central to the routing story: label them first.
PRIORITY_PROTECTED = ["Great Sand Dunes National Park", "Alamosa National Wildlife Refuge",
                      "Monte Vista National Wildlife Refuge", "Baca National Wildlife Refuge",
                      "Sangre De Cristo Conservation Area"]
FOOTER = ("Projection: NAD83 / UTM zone 13N (EPSG:26913). Hillshade from USGS 3DEP 1 arc-second. Data: OpenStreetMap "
          "contributors (ODbL), USGS USPVDB v4.0, NLCD 2024 (MRLC), PAD-US (USGS GAP). Cost values are assumptions "
          "(see README).")


# ============================================================ data access
def _read(name, ds, resampling=Resampling.nearest):
    with rasterio.open(PATHS.processed / name) as s:
        arr = s.read(1, out_shape=(s.height // ds, s.width // ds), resampling=resampling)
        b = s.bounds
    return arr, (b.left, b.right, b.bottom, b.top)


def _read_window(name, bounds, fill=0):
    """Read a window that may extend past the raster edge, padding with `fill`.

    Padded by hand: rasterio's boundless reads (via a warped VRT) segfaulted here.
    """
    with rasterio.open(PATHS.processed / name) as s:
        win = from_bounds(*bounds, s.transform).round_offsets().round_lengths()
        r0, c0, h, w = int(win.row_off), int(win.col_off), int(win.height), int(win.width)
        out = np.full((h, w), fill, dtype="float32" if isinstance(fill, float) else s.dtypes[0])
        rr0, cc0 = max(r0, 0), max(c0, 0)
        rr1, cc1 = min(r0 + h, s.height), min(c0 + w, s.width)
        if rr1 > rr0 and cc1 > cc0:
            data = s.read(1, window=rasterio.windows.Window(cc0, rr0, cc1 - cc0, rr1 - rr0))
            out[rr0 - r0: rr1 - r0, cc0 - c0: cc1 - c0] = data
        b = rasterio.windows.bounds(win, s.transform)
        res = s.res[0]
    return out, (b[0], b[2], b[1], b[3]), res


def hillshade(z: np.ndarray, res: float, azimuth=315.0, altitude=45.0, z_factor=2.0) -> np.ndarray:
    """Standard hillshade (0-1) for a north-up grid; light from the north-west."""
    d_row, d_col = np.gradient(z.astype("float64") * z_factor, res)
    dzdx, dzdy = d_col, -d_row  # east, north
    slope = np.arctan(np.hypot(dzdx, dzdy))
    aspect = np.arctan2(dzdy, -dzdx)
    az = np.radians(360.0 - azimuth + 90.0)
    alt = np.radians(altitude)
    hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    return np.clip(hs, 0, 1)


@lru_cache(maxsize=4)
def _hillshade_full(ds: int):
    dem, ext = _read("dem.tif", ds, Resampling.average)
    dem = np.where(dem < -1000, np.nan, dem)
    with rasterio.open(PATHS.processed / "dem.tif") as s:
        res = s.res[0] * ds
    return hillshade(np.nan_to_num(dem, nan=np.nanmean(dem)), res), ext


@lru_cache(maxsize=1)
def _vectors():
    P = PATHS.processed
    v = dict(counties=gpd.read_file(P / "counties.gpkg"), area=gpd.read_file(P / "study_area.gpkg"),
             roads=gpd.read_file(P / "roads.gpkg"), pad=gpd.read_file(P / "padus.gpkg"))
    v["major_roads"] = v["roads"][v["roads"].highway.isin(MAJOR_ROADS)]
    rows = []
    places = PATHS.raw / "osm_places.json"
    if places.exists():
        for e in json.loads(places.read_text())["elements"]:
            t = e.get("tags", {})
            if t.get("name") and "lon" in e:
                rows.append(dict(name=t["name"], place=t.get("place"),
                                 pop=pd.to_numeric(t.get("population"), errors="coerce"),
                                 geometry=Point(e["lon"], e["lat"])))
    if rows:
        pl = gpd.GeoDataFrame(rows, geometry="geometry", crs=4326).to_crs(v["area"].crs)
        pl["rank"] = pl.place.map({"city": 0, "town": 1, "village": 2})
        pl = pl.sort_values(["rank", "pop"], ascending=[True, False])
        v["places"] = pl[pl.within(v["area"].geometry.iloc[0])]
    else:
        log.warning("osm_places.json missing: maps will have no town labels")
        v["places"] = gpd.GeoDataFrame(columns=["name", "place", "pop", "rank", "geometry"], geometry="geometry",
                                       crs=v["area"].crs)
    b = v["pad"][v["pad"].gap.isin([1, 2]) & ~v["pad"].Unit_Nm.fillna("").str.startswith("Private")]
    b = b.dissolve("Unit_Nm").reset_index()
    b["geometry"] = b.geometry.intersection(v["area"].geometry.iloc[0])
    b = b[~b.geometry.is_empty]
    b["km2"] = b.area / 1e6
    b["prio"] = (~b.Unit_Nm.isin(PRIORITY_PROTECTED)).astype(int)
    v["protected_units"] = b.sort_values(["prio", "km2"], ascending=[True, False])
    return v


@lru_cache(maxsize=1)
def _colorado():
    path = PATHS.processed / "colorado.gpkg"
    if not path.exists():
        co = gpd.read_file(f"zip://{PATHS.raw / 'tl_2024_us_county.zip'}", where="STATEFP = '08'")
        gpd.GeoDataFrame(geometry=[co.union_all()], crs=co.crs).to_crs(26913).to_file(path, driver="GPKG")
    return gpd.read_file(path)


def full_bounds(pad=2000):
    minx, miny, maxx, maxy = _vectors()["area"].total_bounds
    return (minx - pad, miny - pad, maxx + pad, maxy + pad)


# ============================================================ figure layout
def map_figure(bounds, nrows=1, ncols=1, panel_w=10.5, top=0.75, bottom=0.75, left=0.75, right=0.25,
               wspace=0.9, hspace=0.95):
    """A figure whose panels have exactly the map's aspect ratio (no wasted space)."""
    dx, dy = bounds[2] - bounds[0], bounds[3] - bounds[1]
    panel_h = panel_w * dy / dx
    W = left + right + ncols * panel_w + (ncols - 1) * wspace
    H = top + bottom + nrows * panel_h + (nrows - 1) * hspace
    fig, axs = plt.subplots(nrows, ncols, figsize=(W, H), squeeze=False)
    fig.subplots_adjust(left=left / W, right=1 - right / W, bottom=bottom / H, top=1 - top / H,
                        wspace=wspace / panel_w, hspace=hspace / panel_h)
    for ax in axs.flat:
        set_bounds(ax, bounds)
    fig._inch = (W, H)
    return fig, axs


def set_bounds(ax, bounds):
    ax.set_xlim(bounds[0], bounds[2])
    ax.set_ylim(bounds[1], bounds[3])
    ax.set_aspect("equal")
    ax.set_xlabel("")
    ax.set_ylabel("")


def footer(fig, y_in=0.12):
    W, H = fig._inch
    fig.text(0.15 / W, y_in / H, textwrap.fill(FOOTER, int(W * 17)), fontsize=7, color="#555555",
             ha="left", va="bottom")


def _save(fig, name):
    PATHS.figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(PATHS.figures / name, dpi=160, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    log.info("saved outputs/figures/%s", name)


# ============================================================ labels with collision checks
class Labeler:
    """Places labels in priority order, skipping or nudging any that would overlap."""

    OFFSETS = ((5, 3), (5, -11), (-5, 3), (-5, -11), (0, 8), (0, -14))

    def __init__(self, ax):
        self.ax = ax
        self.fig = ax.figure
        self.fig.canvas.draw()
        self.r = self.fig.canvas.get_renderer()
        self.axbox = ax.get_window_extent(self.r)
        self.boxes: list[Bbox] = []

    def block(self, *artists):
        for a in artists:
            if a is not None and hasattr(a, "set_zorder") and a.__class__.__name__ == "Legend":
                a.set_zorder(60)
        for a in artists:
            if a is not None:
                self.boxes.append(a.get_window_extent(self.r).expanded(1.02, 1.05))

    def block_points(self, xs, ys, px=6):
        pts = self.ax.transData.transform(np.column_stack([xs, ys]))
        for x, y in pts:
            self.boxes.append(Bbox.from_extents(x - px, y - px, x + px, y + px))

    def _fits(self, bb):
        a = self.axbox
        return (bb.x0 >= a.x0 + 2 and bb.x1 <= a.x1 - 2 and bb.y0 >= a.y0 + 2 and bb.y1 <= a.y1 - 2
                and not any(bb.overlaps(b) for b in self.boxes))

    def add(self, x, y, s, offsets=None, required=False, **kw):
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            return None
        kw.setdefault("path_effects", HALO)
        kw.setdefault("zorder", 30)
        first = None
        for dx, dy in offsets or self.OFFSETS:
            ha = "center" if dx == 0 else ("left" if dx > 0 else "right")
            va = "center" if dy == 0 and dx != 0 else ("bottom" if dy > 0 else ("top" if dy < 0 else "center"))
            t = self.ax.annotate(s, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, **kw)
            bb = t.get_window_extent(self.r).expanded(1.04, 1.08)
            if self._fits(bb):
                if first is not None:
                    first[0].remove()
                self.boxes.append(bb)
                return t
            if required and first is None:
                first = (t, bb)
            else:
                t.remove()
        if first:
            self.boxes.append(first[1])
            return first[0]
        return None


def label_counties(L, fontsize=9.5):
    for _, c in _vectors()["counties"].iterrows():
        p = c.geometry.representative_point()
        L.add(p.x, p.y, c.NAME.upper(), offsets=((0, 0), (0, 14), (0, -14)), fontsize=fontsize, color="#2b2b2b",
              style="italic", fontweight="bold", alpha=0.85)


def label_places(L, ranks=("city", "town", "village"), fontsize=8.5):
    pl = _vectors()["places"]
    pl = pl[pl.place.isin(ranks)]
    big = pl[pl.place.isin(["city", "town"])]
    L.ax.scatter(big.geometry.x, big.geometry.y, s=22, c="white", edgecolors="black", linewidths=0.9, zorder=25)
    L.block_points(big.geometry.x, big.geometry.y, px=4)
    for _, p in pl.iterrows():
        major = p.place in ("city", "town")
        t = L.add(p.geometry.x, p.geometry.y, p["name"], fontsize=fontsize if major else fontsize - 1.5,
                  fontweight="bold" if major else "normal")
        if t is not None and not major:
            L.ax.scatter([p.geometry.x], [p.geometry.y], s=8, c="white", edgecolors="black", linewidths=0.7, zorder=25)


def label_protected(L, n=12, fontsize=7.2):
    done = 0
    for _, r in _vectors()["protected_units"].iterrows():
        if done >= n:
            break
        geom = r.geometry
        if geom.geom_type in ("MultiPolygon", "GeometryCollection"):
            polys = [g for g in geom.geoms if g.geom_type == "Polygon"]
            if not polys:
                continue
            geom = max(polys, key=lambda g: g.area)
        x0, x1 = L.ax.get_xlim()
        y0, y1 = L.ax.get_ylim()
        geom = geom.intersection(box(x0, y0, x1, y1))
        if geom.is_empty or geom.area < 4e6:
            continue
        if geom.geom_type == "MultiPolygon":
            geom = max(geom.geoms, key=lambda g: g.area)
        p = geom.representative_point()
        t = L.add(p.x, p.y, textwrap.fill(r.Unit_Nm, 18), offsets=((0, 0), (0, 12), (0, -12)),
                  fontsize=fontsize, color="#141464", style="italic", linespacing=0.95)
        done += t is not None


def label_substations(L, subs, fontsize=7.2, with_kv=False):
    for _, r in subs.iterrows():
        nm = r["name"] if isinstance(r["name"], str) and not r["name"].strip().isdigit() else r.sub_id
        if with_kv and pd.notna(r.get("max_kv")):
            nm += f" ({r.max_kv:.0f} kV)"
        L.add(r.geometry.x, r.geometry.y, nm, fontsize=fontsize, color="#7a0000")


# ============================================================ cartographic furniture
def base_map(ax, cfg, roads=True, hs_alpha=1.0):
    hs, ext = _hillshade_full(cfg["plots"]["downsample"])
    ax.imshow(hs, extent=ext, cmap="Greys_r", vmin=-0.15, vmax=1.15, alpha=hs_alpha, interpolation="bilinear",
              zorder=0)
    v = _vectors()
    area = v["area"].geometry.iloc[0]
    gpd.GeoSeries([area.envelope.buffer(30000).difference(area)], crs=v["area"].crs).plot(
        ax=ax, color="white", alpha=0.55, zorder=6)
    if roads:
        v["major_roads"].plot(ax=ax, color="#4d4d4d", lw=0.6, alpha=0.85, zorder=4)
    v["counties"].boundary.plot(ax=ax, color="#1a1a1a", lw=1.0, zorder=7)
    v["area"].boundary.plot(ax=ax, color="#1a1a1a", lw=0.8, ls=(0, (4, 3)), zorder=7)


def cost_overlay(ax, cfg, alpha=0.62):
    ds = cfg["plots"]["downsample"]
    cost, ext = _read("cost.tif", ds)
    reason, _ = _read("blocked_reason.tif", ds)
    rel = cost / base_cost_per_m(cfg)
    rel = np.where(np.isfinite(rel), rel, np.nan)
    im = ax.imshow(rel, extent=ext, cmap="YlOrBr", norm=LogNorm(0.8, 4.0), alpha=alpha, interpolation="nearest",
                   zorder=1)
    blk = np.zeros(reason.shape + (4,))
    for bit in (2, 1, 4):  # protected drawn last
        blk[(reason & bit) > 0] = BLOCK_COLORS[bit]
    ax.imshow(blk, extent=ext, interpolation="nearest", zorder=2)
    return im


def graticule(ax, step=0.5, fontsize=8):
    to_ll = Transformer.from_crs(26913, 4326, always_xy=True)
    to_xy = Transformer.from_crs(4326, 26913, always_xy=True)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    lons, lats = to_ll.transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    style = dict(color="#333333", lw=0.45, ls=(0, (2, 3)), alpha=0.7, zorder=8)
    fmt = (lambda v: f"{v:.0f}") if step >= 1 else (lambda v: f"{v:.1f}") if step >= 0.1 else (lambda v: f"{v:.2f}")
    for lon in np.arange(np.floor(min(lons) / step) * step, max(lons) + step, step):
        la = np.linspace(min(lats) - 1, max(lats) + 1, 200)
        xs, ys = to_xy.transform(np.full_like(la, lon), la)
        ax.plot(xs, ys, **style)
        xb = np.interp(y0, ys, xs)
        if x0 + (x1 - x0) * 0.03 < xb < x1 - (x1 - x0) * 0.03:
            ax.annotate(f"{fmt(abs(lon))}°W", (xb, y0), xytext=(0, -4), textcoords="offset points",
                        ha="center", va="top", fontsize=fontsize, annotation_clip=False)
    for lat in np.arange(np.floor(min(lats) / step) * step, max(lats) + step, step):
        lo = np.linspace(min(lons) - 1, max(lons) + 1, 200)
        xs, ys = to_xy.transform(lo, np.full_like(lo, lat))
        ax.plot(xs, ys, **style)
        yl = np.interp(x0, xs, ys)
        if y0 + (y1 - y0) * 0.03 < yl < y1 - (y1 - y0) * 0.03:
            ax.annotate(f"{fmt(lat)}°N", (x0, yl), xytext=(-4, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=fontsize, rotation=90, annotation_clip=False)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")


def scalebar(ax, loc=(0.035, 0.03), fontsize=8):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    span_km = (x1 - x0) / 1000
    length_km = max(n for n in (0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 20, 25, 50, 100) if n <= span_km / 4)
    L = length_km * 1000
    h = (y1 - y0) * 0.008
    x, y = x0 + loc[0] * (x1 - x0), y0 + loc[1] * (y1 - y0)
    bg = Rectangle((x - L * 0.07, y - h * 2.2), L * 1.2, h * 6.8, facecolor="white", alpha=0.85, edgecolor="none",
                   zorder=20)
    ax.add_patch(bg)
    for i in range(4):
        ax.add_patch(Rectangle((x + i * L / 4, y), L / 4, h, facecolor="black" if i % 2 == 0 else "white",
                               edgecolor="black", lw=0.6, zorder=21))
    for frac in (0, 0.5, 1):
        ax.text(x + L * frac, y + h * 1.6, f"{length_km * frac:g}", ha="center", va="bottom", fontsize=fontsize,
                zorder=21)
    ax.text(x + L * 1.09, y + h * 0.5, "km", ha="left", va="center", fontsize=fontsize - 0.5, zorder=21)
    return bg


def north_arrow(ax, xy=(0.955, 0.935), size=0.065, fontsize=11):
    x, y = xy
    a = ax.annotate("", xy=(x, y), xytext=(x, y - size), xycoords="axes fraction",
                    arrowprops=dict(facecolor="black", edgecolor="white", lw=0.6, width=3.5, headwidth=11,
                                    headlength=10), zorder=22)
    t = ax.text(x, y + 0.006, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=fontsize,
                fontweight="bold", path_effects=HALO, zorder=22)
    return [a, t]


def locator_inset(ax, rect=(0.012, 0.775, 0.21, 0.21), extent=None):
    ins = ax.inset_axes(rect)
    ins.set_zorder(60)
    _colorado().plot(ax=ins, facecolor="#f2f2f2", edgecolor="#333333", lw=0.7)
    _vectors()["counties"].dissolve().plot(ax=ins, facecolor="#d62728", edgecolor="none", alpha=0.85)
    if extent is not None:
        x0, y0, x1, y1 = extent
        ins.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="black", lw=1.0))
    ins.set_xticks([]), ins.set_yticks([])
    ins.set_xlabel(""), ins.set_ylabel("")
    ins.set_aspect("equal")
    for s in ins.spines.values():
        s.set_edgecolor("#555555")
    ins.text(0.5, 0.05, "Colorado", transform=ins.transAxes, ha="center", va="bottom", fontsize=7)
    return ins


def furniture(ax, step=0.5, inset=True, grat_fs=8, extent=None):
    graticule(ax, step=step, fontsize=grat_fs)
    out = [scalebar(ax)] + north_arrow(ax)
    if inset:
        out.append(locator_inset(ax, extent=extent))
    return out


def blocked_handles():
    return [Patch(color=BLOCK_COLORS[4], label="Blocked: PAD-US GAP 1–2"),
            Patch(color=BLOCK_COLORS[2], label="Blocked: slope > 25%"),
            Patch(color=BLOCK_COLORS[1], label="Blocked: open water / ice")]


def base_handles():
    return [Line2D([], [], color="#1a1a1a", lw=1.0, label="County boundary"),
            Line2D([], [], color="#1a1a1a", lw=0.8, ls=(0, (4, 3)), label="15 km study-area buffer"),
            Line2D([], [], color="#4d4d4d", lw=0.8, label="Major road (OSM)")]


# ============================================================ figures
def plot_layers(cfg):
    ds = cfg["plots"]["downsample"]
    fig, axs = map_figure(full_bounds(), nrows=2, ncols=3, panel_w=6.2, top=0.95, bottom=0.75, wspace=0.55,
                          hspace=0.75)
    hs, ext = _hillshade_full(ds)
    v = _vectors()

    def outline(ax):
        v["counties"].boundary.plot(ax=ax, color="#1a1a1a", lw=0.7, zorder=7)
        v["area"].boundary.plot(ax=ax, color="#1a1a1a", lw=0.6, ls=(0, (4, 3)), zorder=7)

    def colorbar(ax, im, label, ticks=None):
        cax = ax.inset_axes((0.60, 0.035, 0.36, 0.025))
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.set_label(label, fontsize=7)
        cb.ax.tick_params(labelsize=6.5)
        if ticks is not None:
            cb.set_ticks(ticks)
        cax.patch.set_alpha(0)
        return cax

    panels = []
    ax = axs[0, 0]
    dem, _ = _read("dem.tif", ds, Resampling.average)
    dem = np.where(dem < -1000, np.nan, dem)
    ax.imshow(hs, extent=ext, cmap="Greys_r", zorder=0)
    im = ax.imshow(dem, extent=ext, cmap="terrain", alpha=0.6, zorder=1)
    panels.append((ax, "a. Elevation (USGS 3DEP 1 arc-second)", [colorbar(ax, im, "Elevation (m)")]))

    ax = axs[0, 1]
    sl, _ = _read("slope_pct.tif", ds, Resampling.average)
    im = ax.imshow(sl, extent=ext, cmap="magma_r", vmin=0, vmax=40, zorder=1)
    panels.append((ax, "b. Slope from the DEM (>25% is blocked)", [colorbar(ax, im, "Slope (%)", [0, 10, 25, 40])]))

    ax = axs[0, 2]
    nl, _ = _read("nlcd.tif", ds)
    codes = sorted(NLCD_COLORS)
    cmap = ListedColormap([NLCD_COLORS[c] for c in codes] + ["white"])
    ax.imshow(hs, extent=ext, cmap="Greys_r", zorder=0)
    ax.imshow(nl, extent=ext, cmap=cmap, norm=BoundaryNorm(codes + [100, 251], cmap.N), alpha=0.8,
              interpolation="nearest", zorder=1)
    leg = ax.legend(handles=[Patch(color=NLCD_COLORS[c], label=NLCD_NAMES[c]) for c in
                             (42, 41, 52, 71, 82, 81, 95, 31, 22, 11)], fontsize=6.3, loc="lower right",
                    framealpha=0.9, ncol=2, columnspacing=0.8, handlelength=1.2)
    panels.append((ax, "c. Land cover (NLCD 2024)", [leg]))

    ax = axs[1, 0]
    gap, _ = _read("gap.tif", ds)
    gcmap = ListedColormap(["#ffffff", "#08306b", "#2171b5", "#9ecae1", "#d9f0d3"])
    ax.imshow(hs, extent=ext, cmap="Greys_r", alpha=0.55, zorder=0)
    ax.imshow(np.ma.masked_equal(gap, 0), extent=ext, cmap=gcmap, vmin=-0.5, vmax=4.5, alpha=0.85,
              interpolation="nearest", zorder=1)
    leg = ax.legend(handles=[Patch(color=gcmap(i), label=l) for i, l in
                             [(1, "GAP 1 (blocked)"), (2, "GAP 2 (blocked)"), (3, "GAP 3 (×1.5)"), (4, "GAP 4 (×1.0)")]],
                    loc="lower right", fontsize=7, framealpha=0.9)
    panels.append((ax, "d. Protected land (PAD-US GAP status)", [leg]))

    ax = axs[1, 1]
    ax.imshow(hs, extent=ext, cmap="Greys_r", alpha=0.5, zorder=0)
    v["roads"].plot(ax=ax, color="#b04a00", lw=0.25, zorder=2)
    v["major_roads"].plot(ax=ax, color="black", lw=0.8, zorder=3)
    leg = ax.legend(handles=[Line2D([], [], color="black", lw=1, label="Major road"),
                             Line2D([], [], color="#b04a00", lw=1, label="Other qualifying road")],
                    loc="lower right", fontsize=7, framealpha=0.9, title="Within 150 m: cost ×0.8", title_fontsize=7)
    panels.append((ax, "e. Roads (OSM) used for the corridor discount", [leg]))

    ax = axs[1, 2]
    ax.imshow(hs, extent=ext, cmap="Greys_r", alpha=0.5, zorder=0)
    lines = gpd.read_file(PATHS.processed / "power_lines.gpkg")
    kvcol = {230: "#d62728", 115: "#ff7f0e", 69: "#2ca02c"}
    for kv, col in kvcol.items():
        lines[lines.max_kv == kv].plot(ax=ax, color=col, lw=1.1, zorder=3)
    lines[lines.max_kv.isna()].plot(ax=ax, color="#7f7f7f", lw=0.8, ls="--", zorder=3)
    subs = gpd.read_file(PATHS.processed / "substations_all.gpkg")
    subs.centroid.plot(ax=ax, color="black", marker="^", markersize=16, zorder=5)
    pv = gpd.read_file(PATHS.processed / "uspvdb.gpkg")
    pv.centroid.plot(ax=ax, color="gold", markersize=30, marker="s", edgecolor="black", zorder=6)
    leg = ax.legend(handles=[Line2D([], [], color=c, lw=1.5, label=f"{k} kV line") for k, c in kvcol.items()]
                    + [Line2D([], [], color="#7f7f7f", ls="--", label="Line, voltage untagged"),
                       Line2D([], [], marker="^", color="black", ls="", label="Substation"),
                       Line2D([], [], marker="s", mfc="gold", mec="black", ls="", label="Solar facility")],
                    loc="lower right", fontsize=6.5, framealpha=0.9)
    panels.append((ax, "f. Grid (OSM) and existing solar (USPVDB)", [leg]))

    for ax, title, extra in panels:
        outline(ax)
        set_bounds(ax, full_bounds())
        graticule(ax, step=1.0, fontsize=7)
        sb = scalebar(ax, fontsize=7)
        na = north_arrow(ax, size=0.07, fontsize=9)
        ax.set_title(title, fontsize=10.5, loc="left")
        ax._extra = [sb] + na + extra
    for ax, _, _ in panels:
        L = Labeler(ax)
        L.block(*ax._extra)
        if ax in (axs[0, 0], axs[1, 1]):
            label_places(L, ranks=("city", "town"), fontsize=7)
        if ax is axs[1, 0]:
            label_protected(L, n=6, fontsize=6)
        if ax is axs[1, 2]:
            label_places(L, ranks=("city", "town"), fontsize=6.5)
    fig.suptitle("Input layers prepared on the 30 m analysis grid", fontsize=14, x=0.01, ha="left",
                 y=1 - 0.25 / fig._inch[1])
    footer(fig)
    _save(fig, "layers_check.png")


def plot_cost_surface(cfg):
    fig, axs = map_figure(full_bounds(), panel_w=11, bottom=1.6, top=0.6)
    ax = axs[0, 0]
    base_map(ax, cfg)
    im = cost_overlay(ax, cfg)
    fx = furniture(ax)
    leg = ax.legend(handles=blocked_handles() + base_handles(), loc="lower right", fontsize=8, framealpha=0.95)
    leg.set_zorder(60)
    ax.set_title("Cost surface for a 115 kV gen-tie line, San Luis Valley", fontsize=13, loc="left")
    W, H = fig._inch
    cax = fig.add_axes([0.3, 0.95 / H, 0.4, 0.13 / H])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Cell cost multiplier (× base cost of a line over flat, open land)", fontsize=9)
    cb.set_ticks([0.8, 1, 1.5, 2, 3, 4], labels=["0.8", "1", "1.5", "2", "3", "4"])
    L = Labeler(ax)
    L.block(leg, *fx)
    label_counties(L)
    label_places(L, ranks=("city", "town"))
    label_protected(L, n=12)
    label_places(L, ranks=("village",))
    footer(fig)
    _save(fig, "cost_surface.png")


def plot_sites_on_cost(cfg):
    fig, axs = map_figure(full_bounds(), panel_w=11, top=0.6, bottom=0.85)
    ax = axs[0, 0]
    base_map(ax, cfg)
    cost_overlay(ax, cfg, alpha=0.45)
    subs = gpd.read_file(PATHS.processed / "substations.gpkg")
    sites = gpd.read_file(PATHS.processed / "sites.gpkg")
    ax.scatter(subs.geometry.x, subs.geometry.y, marker="^", s=75, c="red", edgecolors="black", zorder=15)
    ex = sites[sites.group == "existing"]
    ca = sites[sites.group == "candidate"]
    ax.scatter(ex.geometry.x, ex.geometry.y, marker="s", s=45, c="gold", edgecolors="black", zorder=15)
    ax.scatter(ca.geometry.x, ca.geometry.y, marker="o", s=38, c="cyan", edgecolors="black", zorder=15)
    fx = furniture(ax)
    leg = ax.legend(handles=[Line2D([], [], marker="^", mfc="red", mec="black", ls="", ms=9, label="Substation ≥115 kV (OSM)"),
                             Line2D([], [], marker="s", mfc="gold", mec="black", ls="", ms=8, label="Existing solar (USPVDB)"),
                             Line2D([], [], marker="o", mfc="cyan", mec="black", ls="", ms=7, label="Candidate site (seed 42)")]
                    + blocked_handles() + base_handles(), loc="lower right", fontsize=8, framealpha=0.95)
    ax.set_title("Route endpoints: substations ≥115 kV and solar start points", fontsize=13, loc="left")
    L = Labeler(ax)
    L.block(leg, *fx)
    L.block_points(subs.geometry.x, subs.geometry.y)
    L.block_points(sites.geometry.x, sites.geometry.y, px=5)
    label_counties(L)
    label_places(L, ranks=("city", "town"))
    for _, r in ca.iterrows():
        L.add(r.geometry.x, r.geometry.y, r.site_id, fontsize=6.8, color="#00525e", fontweight="bold")
    label_substations(L, subs[subs["name"].notna()])
    footer(fig)
    _save(fig, "sites_on_cost.png")


def _valley_bounds(sites, subs, pad=9000):
    pts = pd.concat([sites.geometry, subs.geometry])
    minx, miny, maxx, maxy = pts.total_bounds
    fb = full_bounds()
    return (max(minx - pad, fb[0]), max(miny - pad, fb[1]), min(maxx + pad, fb[2]), min(maxy + pad, fb[3]))


def plot_routes(cfg):
    subs = gpd.read_file(PATHS.processed / "substations.gpkg")
    sites = gpd.read_file(PATHS.processed / "sites.gpkg")
    routes = gpd.read_file(PATHS.processed / "routes.gpkg")
    res = pd.read_csv(PATHS.outputs / "site_results.csv")
    used_all = set(res.route_substation.dropna()) | set(res.nearest_substation.dropna())
    bounds = _valley_bounds(sites, subs[subs.sub_id.isin(used_all)])
    fig, axs = map_figure(bounds, ncols=2, panel_w=10.5, top=0.95, bottom=0.8, wspace=0.7)
    for ax, group in zip(axs[0], ["existing", "candidate"]):
        base_map(ax, cfg)
        cost_overlay(ax, cfg, alpha=0.35)
        set_bounds(ax, bounds)
        r = routes[routes.group == group]
        r[r.kind == "straight_to_nearest"].plot(ax=ax, color="black", lw=1.1, ls=(0, (1.5, 1.5)), zorder=9)
        r[r.kind == "least_cost"].plot(ax=ax, color="white", lw=3.6, zorder=9)
        r[r.kind == "least_cost"].plot(ax=ax, color="crimson", lw=1.9, zorder=10)
        g = res[res.group == group]
        used = set(g.route_substation.dropna()) | set(g.nearest_substation.dropna())
        su, so = subs[subs.sub_id.isin(used)], subs[~subs.sub_id.isin(used)]
        ax.scatter(so.geometry.x, so.geometry.y, marker="^", s=40, c="#ffb3b3", edgecolors="#555555", zorder=14)
        ax.scatter(su.geometry.x, su.geometry.y, marker="^", s=85, c="red", edgecolors="black", zorder=15)
        s = sites[sites.group == group]
        ax.scatter(s.geometry.x, s.geometry.y, marker="s" if group == "existing" else "o", s=42,
                   c="gold" if group == "existing" else "cyan", edgecolors="black", zorder=16)
        set_bounds(ax, bounds)
        fx = furniture(ax, step=0.25, inset=(group == "existing"), extent=bounds)
        leg = ax.legend(handles=[Line2D([], [], color="crimson", lw=2, label="Least-cost route"),
                                 Line2D([], [], color="black", lw=1.1, ls=(0, (1.5, 1.5)), label="Straight line to nearest substation"),
                                 Line2D([], [], marker="^", mfc="red", mec="black", ls="", ms=9, label="Substation reached or nearest"),
                                 Line2D([], [], marker="^", mfc="#ffb3b3", mec="#555555", ls="", ms=7, label="Other ≥115 kV substation"),
                                 Line2D([], [], marker="s" if group == "existing" else "o", ls="",
                                        mfc="gold" if group == "existing" else "cyan", mec="black", ms=8,
                                        label="Existing solar facility" if group == "existing" else "Candidate site (label: cost ratio)")]
                        + blocked_handles(), loc="lower right", fontsize=8, framealpha=0.95)
        ax.set_title("Existing solar facilities (USPVDB, n = 12)" if group == "existing"
                     else "Candidate sites (n = 30)", fontsize=12, loc="left")
        L = Labeler(ax)
        L.block(leg, *fx)
        L.block_points(subs.geometry.x, subs.geometry.y)
        L.block_points(s.geometry.x, s.geometry.y, px=5)
        # sites first: they are the subject of the map
        for _, rr in g.iterrows():
            p = s[s.site_id == rr.site_id].geometry.iloc[0]
            if group == "candidate":
                txt, kw = f"{rr.site_id} ×{rr.cost_ratio:.2f}", dict(fontweight="bold" if
                                                                      (rr.cost_ratio > 1.2 or rr.different_substation) else "normal")
            else:
                txt, kw = (rr["name"] if isinstance(rr["name"], str) else rr.site_id), {}
            L.add(p.x, p.y, txt, fontsize=7.2, color="#1a1a1a", required=(group == "existing"), **kw)
        label_substations(L, su)
        label_places(L, ranks=("city", "town"), fontsize=8.5)
        label_protected(L, n=8)
    fig.suptitle("Least-cost gen-tie routes vs straight-line distance to the nearest substation", fontsize=15,
                 x=0.01, ha="left", y=1 - 0.2 / fig._inch[1])
    footer(fig)
    _save(fig, "routes_vs_straight.png")


def plot_validation(cfg):
    actual = gpd.read_file(PATHS.processed / "actual_genties.gpkg")
    routes = gpd.read_file(PATHS.processed / "routes.gpkg")
    subs = gpd.read_file(PATHS.processed / "substations_all.gpkg")
    sites = gpd.read_file(PATHS.processed / "sites.gpkg")
    pv = gpd.read_file(PATHS.processed / "uspvdb.gpkg")
    lines = gpd.read_file(PATHS.processed / "power_lines.gpkg")
    roads = _vectors()["roads"]
    vr_path = PATHS.outputs / "validation_results.csv"
    vr = pd.read_csv(vr_path) if vr_path.exists() and vr_path.stat().st_size > 1 else pd.DataFrame()
    ids = list(vr.site_id) if len(vr) else []
    if not ids:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.text(0.5, 0.5, "No facility could be matched to an OSM gen-tie\nwith high or medium confidence.",
                ha="center", va="center", fontsize=13)
        ax.axis("off")
        _save(fig, "validation_overlay.png")
        return
    n = len(ids)
    ncol = min(2, n)
    nrow = int(np.ceil(n / ncol))
    fig, axs = map_figure((0, 0, 1, 1), nrows=nrow, ncols=ncol, panel_w=8, top=0.75, bottom=1.4, wspace=0.75,
                          hspace=1.05)
    existing = sites[sites.group == "existing"].reset_index(drop=True)
    codes = sorted(NLCD_COLORS)
    lc_cmap = ListedColormap([NLCD_COLORS[c] for c in codes] + ["white"])
    lc_norm = BoundaryNorm(codes + [100, 251], lc_cmap.N)
    for ax, sid in zip(axs.flat, ids):
        a = actual[actual.site_id == sid]
        r = routes[routes.site_id == sid]
        idx = existing.index[existing.site_id == sid][0]
        fac = pv.iloc[[idx]]
        geoms = pd.concat([a.geometry, r[r.kind != "straight_to_route_substation"].geometry, fac.geometry])
        minx, miny, maxx, maxy = geoms.total_bounds
        half = max(maxx - minx, maxy - miny) / 2 * 1.25 + 700
        cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
        bounds = (cx - half, cy - half, cx + half, cy + half)
        dem, ext, res = _read_window("dem.tif", bounds, fill=np.nan)
        dem = np.where(dem < -1000, np.nan, dem)
        ax.imshow(hillshade(np.nan_to_num(dem, nan=np.nanmean(dem)), res), extent=ext, cmap="Greys_r",
                  vmin=-0.2, vmax=1.2, zorder=0)
        nl, ext2, _ = _read_window("nlcd.tif", bounds, fill=250)
        ax.imshow(nl, extent=ext2, cmap=lc_cmap, norm=lc_norm, alpha=0.32, interpolation="nearest", zorder=1)
        win = box(*bounds).buffer(half * 0.3)
        roads[roads.intersects(win)].plot(ax=ax, color="#6e6e6e", lw=0.8, zorder=2)
        fac.plot(ax=ax, color="gold", edgecolor="black", alpha=0.75, zorder=3)
        lines[lines.intersects(win)].plot(ax=ax, color="#3a3ac0", lw=0.9, ls=(0, (3, 2)), alpha=0.75, zorder=4)
        a.plot(ax=ax, color="#1f3cff", lw=6, alpha=0.45, zorder=5)
        r[r.kind == "straight_to_nearest"].plot(ax=ax, color="black", lw=1.5, ls=(0, (1.5, 1.5)), zorder=6)
        r[r.kind == "least_cost"].plot(ax=ax, color="white", lw=3.8, zorder=7)
        r[r.kind == "least_cost"].plot(ax=ax, color="crimson", lw=2.2, zorder=8)
        ss = subs[subs.intersects(win)]
        ss.plot(ax=ax, facecolor="none", edgecolor="#7a0000", lw=1.2, zorder=9)
        c = ss.geometry.centroid
        ax.scatter(c.x, c.y, marker="^", s=75, c="red", edgecolors="black", zorder=10)
        set_bounds(ax, bounds)
        span = 2 * half
        fx = furniture(ax, step=0.01 if span < 4000 else 0.02 if span < 9000 else 0.05 if span < 25000 else 0.1,
                       inset=False, grat_fs=7)
        row = vr[vr.site_id == sid].iloc[0]
        ax.set_title(f"{sid} {row.facility}  ({row.confidence} confidence)\n"
                     f"Mean distance to real line: least-cost {row.lc_mean_deviation_m:,.0f} m, straight "
                     f"{row.sl_mean_deviation_m:,.0f} m · within 250 m: {row.lc_share_within:.0%} vs "
                     f"{row.sl_share_within:.0%}", fontsize=9.5, loc="left")
        L = Labeler(ax)
        L.block(*fx)
        L.block_points(c.x, c.y)
        fc = fac.geometry.iloc[0].representative_point()
        L.add(fc.x, fc.y, textwrap.fill(row.facility, 22), offsets=((0, 0), (0, 14), (0, -14)), fontsize=7.5,
              fontweight="bold", color="#5c4400")
        lab = ss.assign(geometry=c)
        lab = lab[lab["name"].notna()]
        lab["sub_id"] = lab["osm_id"]
        label_substations(L, lab, fontsize=7.5, with_kv=True)
    for ax in list(axs.flat)[n:]:
        ax.axis("off")
    W, H = fig._inch
    fig.legend(handles=[Patch(facecolor="gold", edgecolor="black", alpha=0.75, label="Solar facility (USPVDB)"),
                        Line2D([], [], color="#1f3cff", lw=6, alpha=0.45, label="Actual gen-tie traced in OSM"),
                        Line2D([], [], color="crimson", lw=2.2, label="Least-cost route (model)"),
                        Line2D([], [], color="black", ls=(0, (1.5, 1.5)), label="Straight line to nearest substation"),
                        Line2D([], [], color="#3a3ac0", ls=(0, (3, 2)), label="Other OSM power lines"),
                        Line2D([], [], color="#6e6e6e", label="Road (OSM)"),
                        Line2D([], [], marker="^", mfc="red", mec="black", ls="", ms=9, label="Substation (OSM outline)"),
                        Patch(facecolor="#ccb879", alpha=0.6, label="Background: NLCD 2024 over hillshade")],
               loc="lower center", ncol=4, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.5 / H))
    fig.suptitle("Validation: modelled routes vs the gen-ties actually built", fontsize=15, x=0.01, ha="left",
                 y=1 - 0.15 / H)
    footer(fig)
    _save(fig, "validation_overlay.png")


# ============================================================ folium
def folium_map(cfg):
    import folium
    subs = gpd.read_file(PATHS.processed / "substations.gpkg").to_crs(4326)
    sites = gpd.read_file(PATHS.processed / "sites.gpkg").to_crs(4326)
    routes = gpd.read_file(PATHS.processed / "routes.gpkg").to_crs(4326)
    res = pd.read_csv(PATHS.outputs / "site_results.csv")
    counties = gpd.read_file(PATHS.processed / "counties.gpkg").to_crs(4326)
    pad = gpd.read_file(PATHS.processed / "padus.gpkg")
    pad = pad[pad.gap.isin([1, 2])].copy()
    pad["geometry"] = pad.geometry.simplify(60)
    pad = pad.to_crs(4326)[["Unit_Nm", "gap", "geometry"]]
    actual = gpd.read_file(PATHS.processed / "actual_genties.gpkg")
    c = counties.union_all().centroid
    m = folium.Map(location=[c.y, c.x], zoom_start=8, tiles="OpenStreetMap")
    folium.TileLayer(tiles="https://basemap.nationalmap.gov/arcgis/rest/services/USGSTopo/MapServer/tile/{z}/{y}/{x}",
                     attr="USGS The National Map", name="USGS Topo").add_to(m)
    folium.GeoJson(counties[["NAME", "geometry"]], name="Counties",
                   style_function=lambda f: {"color": "#333", "weight": 1.5, "fill": False}).add_to(m)
    folium.GeoJson(pad, name="Blocked: PAD-US GAP 1-2", tooltip=folium.GeoJsonTooltip(["Unit_Nm", "gap"]),
                   style_function=lambda f: {"color": "#2c2c8c", "weight": 0.5, "fillOpacity": 0.25}).add_to(m)
    rr = routes.merge(res[["site_id", "least_cost", "route_km", "detour_ratio", "cost_ratio"]], on="site_id")
    lc = rr[rr.kind == "least_cost"].copy()
    lc["least_cost"] = lc.least_cost.map(lambda x: f"${x:,.0f}")
    lc = lc.round(2)
    folium.GeoJson(lc, name="Least-cost routes",
                   tooltip=folium.GeoJsonTooltip(["site_id", "least_cost", "route_km", "detour_ratio", "cost_ratio"]),
                   style_function=lambda f: {"color": "crimson", "weight": 3}).add_to(m)
    folium.GeoJson(rr[rr.kind == "straight_to_nearest"][["site_id", "geometry"]], name="Straight line to nearest",
                   style_function=lambda f: {"color": "black", "weight": 1.5, "dashArray": "4 4"}).add_to(m)
    if len(actual):
        folium.GeoJson(actual.to_crs(4326)[["site_id", "confidence", "geometry"]], name="Actual gen-ties (OSM)",
                       tooltip=folium.GeoJsonTooltip(["site_id", "confidence"]),
                       style_function=lambda f: {"color": "blue", "weight": 5, "opacity": 0.5}).add_to(m)
    fg = folium.FeatureGroup(name="Substations >= 115 kV").add_to(m)
    for _, s in subs.iterrows():
        folium.RegularPolygonMarker([s.geometry.y, s.geometry.x], number_of_sides=3, rotation=30, radius=8, color="black",
                                    fill_color="red", fill_opacity=1,
                                    tooltip=f"{s.sub_id} {s['name'] or ''} ({s.max_kv:.0f} kV)").add_to(fg)
    fg = folium.FeatureGroup(name="Sites").add_to(m)
    for _, s in sites.iterrows():
        folium.CircleMarker([s.geometry.y, s.geometry.x], radius=5, color="black", weight=1, fill_opacity=1,
                            fill_color="gold" if s.group == "existing" else "cyan",
                            tooltip=f"{s.site_id} {s['name'] or ''} ({s.group})").add_to(fg)
    folium.LayerControl().add_to(m)
    x0, y0, x1, y1 = sites.total_bounds
    m.fit_bounds([[y0, x0], [y1, x1]], padding=(20, 20))
    m.save(PATHS.outputs / "tieline_map.html")
    log.info("saved outputs/tieline_map.html")


def export_web_layers(cfg):
    """Small WGS84 GeoJSON copies of the vector results for the Streamlit dashboard.

    They live in outputs/ (committed), so the dashboard runs without the 2 GB data folder.
    """
    out = PATHS.outputs / "geo"
    out.mkdir(exist_ok=True)
    subs = gpd.read_file(PATHS.processed / "substations.gpkg")
    subs = subs[["sub_id", "name", "max_kv", "geometry"]].to_crs(4326)
    sites = gpd.read_file(PATHS.processed / "sites.gpkg")[["site_id", "group", "name", "geometry"]].to_crs(4326)
    routes = gpd.read_file(PATHS.processed / "routes.gpkg")[["site_id", "kind", "geometry"]]
    routes["geometry"] = routes.geometry.simplify(15)
    routes = routes.to_crs(4326)
    actual = gpd.read_file(PATHS.processed / "actual_genties.gpkg")[["site_id", "confidence", "geometry"]].to_crs(4326)
    counties = gpd.read_file(PATHS.processed / "counties.gpkg")[["NAME", "geometry"]]
    counties["geometry"] = counties.geometry.simplify(200)
    counties = counties.to_crs(4326)
    for name, g in [("substations", subs), ("sites", sites), ("routes", routes),
                    ("actual_genties", actual), ("counties", counties)]:
        g.to_file(out / f"{name}.geojson", driver="GeoJSON", COORDINATE_PRECISION=6)
    log.info("saved outputs/geo/*.geojson")


def run(cfg=None):
    from .common import load_config
    cfg = cfg or load_config()
    export_web_layers(cfg)
    plot_layers(cfg)
    plot_cost_surface(cfg)
    plot_sites_on_cost(cfg)
    plot_routes(cfg)
    plot_validation(cfg)
    folium_map(cfg)


if __name__ == "__main__":
    run()
