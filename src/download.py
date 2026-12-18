"""Stage 1: download and cache the five data sources (plus TIGER county boundaries).

Every download is cached in data/raw/. A source that is already cached is not
fetched again. If a download fails the stage raises, so nothing downstream runs
on missing or substitute data. Each source's URL, version and retrieval date are
logged to data/raw/sources_log.json and rendered to data/SOURCES.md.
"""
from __future__ import annotations

import json
import math
import time
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import requests
from rasterio.merge import merge
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

from .common import PATHS, get_logger, load_config, val

log = get_logger("download")
LOG_FILE = "sources_log.json"


class DownloadError(RuntimeError):
    pass


# --------------------------------------------------------------------------- utils
def _record(name: str, **info) -> None:
    path = PATHS.raw / LOG_FILE
    data = json.loads(path.read_text()) if path.exists() else {}
    info.setdefault("retrieved", date.today().isoformat())
    data[name] = info
    path.write_text(json.dumps(data, indent=2))


def _fetch(url: str, dest: Path, headers: dict | None = None, retries: int = 3) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        log.info("cached: %s", dest.name)
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    last = None
    for attempt in range(1, retries + 1):
        try:
            log.info("downloading %s (attempt %d)", url, attempt)
            with requests.get(url, stream=True, timeout=120, headers=headers) as r:
                r.raise_for_status()
                if "text/html" in r.headers.get("content-type", ""):
                    raise DownloadError(f"{url} returned an HTML page, not a data file")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            tmp.rename(dest)
            log.info("saved %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
            return dest
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(5 * attempt)
    raise DownloadError(f"Failed to download {url}: {last}")


# --------------------------------------------------------------------- study area
def study_area(cfg: dict) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Return (counties, buffered study area), both in the project CRS."""
    src = cfg["sources"]["tiger_counties"]
    z = _fetch(src["url"], PATHS.raw / Path(src["url"]).name)
    _record("tiger_counties", url=src["url"], version=src["version"], file=z.name)
    sa = cfg["study_area"]
    allc = gpd.read_file(f"zip://{z}")
    counties = allc[(allc.STATEFP == sa["state_fips"]) & (allc.NAME.isin(sa["counties"]))]
    missing = set(sa["counties"]) - set(counties.NAME)
    if missing:
        raise DownloadError(f"Counties not found in TIGER file: {missing}")
    counties = counties[["GEOID", "NAME", "geometry"]].to_crs(sa["crs"]).reset_index(drop=True)
    buf = float(val(sa["buffer_m"]))
    area = gpd.GeoDataFrame(geometry=[counties.union_all().buffer(buf)], crs=sa["crs"])
    PATHS.processed.mkdir(parents=True, exist_ok=True)
    counties.to_file(PATHS.processed / "counties.gpkg", driver="GPKG")
    area.to_file(PATHS.processed / "study_area.gpkg", driver="GPKG")
    log.info("study area: %d counties, buffer %.0f m, %.0f km2", len(counties), buf, area.area.iloc[0] / 1e6)
    return counties, area


def bbox_wgs84(area: gpd.GeoDataFrame) -> tuple[float, float, float, float]:
    return tuple(area.to_crs(4326).total_bounds)  # minx, miny, maxx, maxy


# -------------------------------------------------------------------------- OSM
def _overpass(cfg: dict, query: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        log.info("cached: %s", dest.name)
        return dest
    o = cfg["sources"]["overpass"]
    last = None
    for ep in o["endpoints"]:
        for attempt in range(1, 3):
            try:
                log.info("Overpass %s -> %s (attempt %d)", ep, dest.name, attempt)
                r = requests.post(ep, data={"data": query}, timeout=o["timeout_s"] + 60,
                                  headers={"User-Agent": o["user_agent"]})
                r.raise_for_status()
                js = r.json()
                if "remark" in js and "error" in js["remark"].lower():
                    raise DownloadError(js["remark"])
                dest.write_text(json.dumps(js))
                _record(dest.stem, url=ep, query=query,
                        version=js.get("osm3s", {}).get("timestamp_osm_base", "unknown"),
                        file=dest.name, elements=len(js.get("elements", [])))
                log.info("%s: %d elements", dest.name, len(js["elements"]))
                return dest
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(10 * attempt)
    raise DownloadError(f"Overpass query for {dest.name} failed on every endpoint: {last}")


def download_osm(cfg: dict, bbox: tuple) -> None:
    minx, miny, maxx, maxy = bbox
    b = f"({miny:.5f},{minx:.5f},{maxy:.5f},{maxx:.5f})"
    t = cfg["sources"]["overpass"]["timeout_s"]
    hw = "|".join(cfg["cost"]["roads"]["highway_values"])
    _overpass(cfg, f'[out:json][timeout:{t}];nwr["power"="substation"]{b};out tags geom;',
              PATHS.raw / "osm_substations.json")
    _overpass(cfg, f'[out:json][timeout:{t}];way["power"="line"]{b};out body geom;',
              PATHS.raw / "osm_power_lines.json")
    _overpass(cfg, f'[out:json][timeout:{t}];way["highway"~"^({hw})$"]{b};out tags geom;',
              PATHS.raw / "osm_roads.json")
    # Place names, used only as map labels (not in the analysis).
    _overpass(cfg, f'[out:json][timeout:{t}];node["place"~"^(city|town|village)$"]{b};out body;',
              PATHS.raw / "osm_places.json")


# ---------------------------------------------------------------------- USPVDB
def download_uspvdb(cfg: dict) -> None:
    s = cfg["sources"]["uspvdb"]
    z = _fetch(s["url"], PATHS.raw / s["filename"])
    _record("uspvdb", url=s["url"], landing=s["landing"], version=s["version"], file=z.name)


# ---------------------------------------------------------------------- PAD-US
def download_padus(cfg: dict, bbox: tuple) -> None:
    """Query the USGS PAD-US feature service for every feature touching the bbox."""
    s = cfg["sources"]["padus"]
    dest = PATHS.raw / "padus_gap_status.geojson"
    if dest.exists() and dest.stat().st_size > 0:
        log.info("cached: %s", dest.name)
    else:
        base = dict(where="1=1", geometry=",".join(f"{x:.5f}" for x in bbox), geometryType="esriGeometryEnvelope",
                    inSR=4326, spatialRel="esriSpatialRelIntersects", outFields="*", outSR=4326, f="geojson",
                    orderByFields="OBJECTID", resultRecordCount=s["page_size"])
        cnt = requests.get(s["service"] + "/query", params=dict(base, returnCountOnly="true", f="json"), timeout=120)
        cnt.raise_for_status()
        expected = cnt.json()["count"]
        feats, offset = [], 0
        while offset < expected:
            for attempt in range(1, 4):
                try:
                    r = requests.get(s["service"] + "/query", params=dict(base, resultOffset=offset), timeout=300)
                    r.raise_for_status()
                    page = r.json()
                    if "features" not in page:
                        raise DownloadError(str(page)[:300])
                    break
                except Exception as e:  # noqa: BLE001
                    if attempt == 3:
                        raise DownloadError(f"PAD-US query failed at offset {offset}: {e}") from e
                    time.sleep(10 * attempt)
            if not page["features"]:
                break
            feats += page["features"]
            offset += len(page["features"])
            log.info("PAD-US: %d / %d features", len(feats), expected)
        if len(feats) != expected:
            raise DownloadError(f"PAD-US returned {len(feats)} features, expected {expected}")
        dest.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    _record("padus", url=s["service"], landing=s["item"], version=s["version"], file=dest.name,
            note="all features intersecting the study-area bounding box")


# ------------------------------------------------------------------------- DEM
def dem_tiles(bbox: tuple) -> list[str]:
    minx, miny, maxx, maxy = bbox
    tiles = []
    for top in range(math.floor(miny) + 1, math.ceil(maxy) + 1):
        for west in range(math.floor(minx), math.ceil(maxx)):
            tiles.append(f"n{top:02d}w{-west:03d}")
    return tiles


def download_dem(cfg: dict, bbox: tuple) -> None:
    dest = PATHS.raw / "dem_3dep_1as.tif"
    s = cfg["sources"]["dem"]
    tiles = dem_tiles(bbox)
    urls = [s["tile_url"].format(tile=t) for t in tiles]
    if not dest.exists():
        pad = 0.02
        b = (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad)
        log.info("reading %d DEM tiles (windowed): %s", len(tiles), ", ".join(tiles))
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5",
                          GDAL_HTTP_RETRY_DELAY="3"):
            srcs = []
            try:
                for u in urls:
                    srcs.append(rasterio.open("/vsicurl/" + u))
            except Exception as e:  # noqa: BLE001
                raise DownloadError(f"Could not open DEM tile {u}: {e}") from e
            arr, tr = merge(srcs, bounds=b)
            prof = srcs[0].profile.copy()
            for x in srcs:
                x.close()
        prof.update(driver="GTiff", height=arr.shape[1], width=arr.shape[2], transform=tr,
                    compress="deflate", tiled=True, blockxsize=512, blockysize=512, count=1)
        with rasterio.open(dest, "w", **prof) as d:
            d.write(arr)
        log.info("saved %s %s", dest.name, arr.shape)
    else:
        log.info("cached: %s", dest.name)
    _record("dem_3dep", url=s["tile_url"], tiles=tiles, version=s["version"], file=dest.name)


# ------------------------------------------------------------------------ NLCD
def download_nlcd(cfg: dict, area: gpd.GeoDataFrame) -> None:
    dest = PATHS.raw / "nlcd_2024_clip.tif"
    s = cfg["sources"]["nlcd"]
    if not dest.exists():
        # Remote windowed reads inside the zip are impractically slow (the member is
        # deflate-compressed), so the full CONUS zip (~1.4 GB) is cached first.
        z = _fetch(s["url"], PATHS.raw / Path(s["url"]).name)
        path = f"/vsizip/{z}/{s['member']}"
        log.info("reading NLCD window from %s", z.name)
        try:
            with rasterio.open(path) as src:
                l, b, r, t = transform_bounds(area.crs, src.crs, *area.total_bounds, densify_pts=50)
                pad = 600
                win = from_bounds(l - pad, b - pad, r + pad, t + pad, src.transform).round_offsets().round_lengths()
                arr = src.read(1, window=win)
                prof = src.profile.copy()
                prof.update(height=arr.shape[0], width=arr.shape[1], transform=src.window_transform(win),
                            compress="deflate", tiled=True, blockxsize=512, blockysize=512, BIGTIFF="NO")
        except Exception as e:  # noqa: BLE001
            raise DownloadError(f"NLCD read failed: {e}") from e
        if not np.isin(arr, [11, 21, 52, 71, 82]).any():
            raise DownloadError("NLCD window has no recognised land cover codes")
        with rasterio.open(dest, "w", **prof) as d:
            d.write(arr, 1)
        log.info("saved %s %s", dest.name, arr.shape)
    else:
        log.info("cached: %s", dest.name)
    _record("nlcd", url=s["url"], member=s["member"], version=s["version"], file=dest.name,
            note="study-area window clipped from the cached CONUS GeoTIFF inside the zip")


# ------------------------------------------------------------------ SOURCES.md
def write_sources_md(cfg: dict) -> None:
    data = json.loads((PATHS.raw / LOG_FILE).read_text())
    lines = [
        "# Data sources",
        "",
        "Written by `src/download.py`. One entry per cached download in `data/raw/`.",
        "",
        "| Key | Version | Retrieved | File | URL |",
        "|---|---|---|---|---|",
    ]
    for k, v in sorted(data.items()):
        lines.append(f"| {k} | {v.get('version', '')} | {v.get('retrieved', '')} | "
                     f"`{v.get('file', '')}` | {v.get('url', '')} |")
    lines += ["", "## Notes", ""]
    for k, v in sorted(data.items()):
        extra = {kk: vv for kk, vv in v.items() if kk not in {"version", "retrieved", "file", "url"}}
        if extra:
            lines.append(f"- **{k}**: " + "; ".join(f"{kk}: `{vv}`" for kk, vv in extra.items()))
    lines += [
        "",
        "## Reference document (not processed as data)",
        "",
        "MISO *Transmission Cost Estimation Guide*: **not retrieved**. No current edition was "
        "publicly downloadable, and the filed MTEP21 copy at "
        "https://interchange.puc.texas.gov/Documents/53601_1_1208306.PDF returned HTTP 403. "
        "All cost values in `config/costs.yaml` are therefore marked `assumption`.",
        "",
        "OpenStreetMap data © OpenStreetMap contributors, available under the ODbL.",
    ]
    PATHS.sources_md.write_text("\n".join(lines) + "\n")
    log.info("wrote %s", PATHS.sources_md)


def run(cfg: dict | None = None) -> None:
    cfg = cfg or load_config()
    PATHS.ensure()
    counties, area = study_area(cfg)
    bbox = bbox_wgs84(area)
    log.info("study area bbox (WGS84): %s", ", ".join(f"{x:.3f}" for x in bbox))
    download_osm(cfg, bbox)
    download_uspvdb(cfg)
    download_dem(cfg, bbox)
    download_nlcd(cfg, area)
    download_padus(cfg, bbox)
    write_sources_md(cfg)


if __name__ == "__main__":
    run()
