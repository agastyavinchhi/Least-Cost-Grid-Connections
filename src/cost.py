"""Stage 3: build the cost surface ($/m per cell) from config/costs.yaml.

cell_cost = base_cost_per_m * landcover_mult * slope_mult * protected_mult * road_mult

Blocked cells (and cells outside the buffered study area) are set to +inf, which
skimage's MCP treats as impassable.
"""
from __future__ import annotations

import numpy as np

from .common import BLOCKED, PATHS, base_cost_per_m, get_logger, load_config, val
from .prepare import Grid, read_raster, write_raster

log = get_logger("cost")

# bit flags for the blocked-reason raster
B_LANDCOVER, B_SLOPE, B_PROTECTED, B_OUTSIDE = 1, 2, 4, 8


def scale_mult(m, factor: float):
    """Move a multiplier's distance from 1.0 by `factor` (blocked stays blocked)."""
    if m == BLOCKED:
        return BLOCKED
    return 1.0 + (float(m) - 1.0) * factor


def multiplier_table(cfg: dict, factor: float = 1.0) -> dict:
    """All multipliers in one dict, optionally scaled for the sensitivity check."""
    c = cfg["cost"]
    lc = {int(k): scale_mult(val(v), factor) for k, v in c["landcover"]["classes"].items()}
    slope = [(v["max_pct"], scale_mult(v["value"], factor)) for v in c["slope"]]
    prot = {int(k): scale_mult(val(v), factor) for k, v in c["protected"].items()}
    return dict(
        landcover=lc,
        landcover_default=scale_mult(val(c["landcover"]["default"]), factor),
        slope=slope,
        protected=prot,
        road=scale_mult(val(c["roads"]["multiplier"]), factor),
    )


def _lookup(codes: np.ndarray, table: dict, default) -> tuple[np.ndarray, np.ndarray]:
    mult = np.full(codes.shape, 1.0 if default == BLOCKED else float(default), dtype="float32")
    blocked = np.zeros(codes.shape, dtype=bool)
    if default == BLOCKED:
        blocked[:] = True
    for code, m in table.items():
        sel = codes == code
        if m == BLOCKED:
            blocked |= sel
            mult[sel] = 1.0
        else:
            blocked[sel] = False
            mult[sel] = m
    return mult, blocked


def slope_multiplier(slope: np.ndarray, bins: list) -> tuple[np.ndarray, np.ndarray]:
    mult = np.ones(slope.shape, dtype="float32")
    blocked = np.zeros(slope.shape, dtype=bool)
    lower = -np.inf
    for upper, m in bins:
        up = np.inf if upper is None else float(upper)
        sel = (slope >= lower) & (slope < up)
        if m == BLOCKED:
            blocked |= sel
        else:
            mult[sel] = m
        lower = up
    blocked |= np.isnan(slope)
    return mult, blocked


def build_cost(nlcd, slope, gap, road_near, inside, cfg: dict, factor: float = 1.0):
    """Return (cost $/m float64 with inf for blocked, blocked-reason uint8)."""
    t = multiplier_table(cfg, factor)
    lc_m, lc_b = _lookup(nlcd, t["landcover"], t["landcover_default"])
    sl_m, sl_b = slope_multiplier(slope, t["slope"])
    pr_m, pr_b = _lookup(gap, t["protected"], 1.0)
    rd_m = np.where(road_near.astype(bool), np.float32(t["road"]), np.float32(1.0))

    cost = base_cost_per_m(cfg) * lc_m.astype("float64") * sl_m * pr_m * rd_m
    reason = (lc_b * B_LANDCOVER | sl_b * B_SLOPE | pr_b * B_PROTECTED
              | (inside == 0) * B_OUTSIDE).astype("uint8")
    cost[reason > 0] = np.inf
    return cost, reason


def load_layers():
    P = PATHS.processed
    return dict(nlcd=read_raster(P / "nlcd.tif"), slope=read_raster(P / "slope_pct.tif"),
                gap=read_raster(P / "gap.tif"), road_near=read_raster(P / "road_near.tif"),
                inside=read_raster(P / "study_mask.tif"))


def run(cfg: dict | None = None) -> None:
    cfg = cfg or load_config()
    L = load_layers()
    grid = Grid.from_file(PATHS.processed / "dem.tif")
    cost, reason = build_cost(cfg=cfg, **L)
    write_raster(PATHS.processed / "cost.tif", cost.astype("float32"), grid)
    write_raster(PATHS.processed / "blocked_reason.tif", reason, grid)
    ins = L["inside"] == 1
    log.info("base cost %.1f $/m (%s $/mile, %s)", base_cost_per_m(cfg),
             f"{val(cfg['cost']['base_cost_per_mile']):,}", cfg["cost"]["base_cost_per_mile"]["source"])
    log.info("blocked cells inside study area: %.1f%% (landcover %.1f%%, slope %.1f%%, protected %.1f%%)",
             100 * (reason[ins] > 0).mean(), 100 * (reason[ins] & B_LANDCOVER > 0).mean(),
             100 * (reason[ins] & B_SLOPE > 0).mean(), 100 * (reason[ins] & B_PROTECTED > 0).mean())
    fin = cost[np.isfinite(cost)]
    log.info("passable cell cost: min %.0f, median %.0f, max %.0f $/m", fin.min(), np.median(fin), fin.max())
    from .maps import plot_cost_surface
    plot_cost_surface(cfg)


if __name__ == "__main__":
    run()
