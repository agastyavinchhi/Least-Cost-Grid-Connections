import numpy as np

from src.common import base_cost_per_m, load_config
from src.cost import B_LANDCOVER, B_OUTSIDE, B_PROTECTED, B_SLOPE, build_cost, multiplier_table


def _layers():
    nlcd = np.array([[82, 42, 23, 11]], dtype="uint8")
    slope = np.array([[5.0, 15.0, 5.0, 5.0]], dtype="float32")
    gap = np.array([[0, 3, 0, 0]], dtype="uint8")
    road = np.array([[1, 0, 0, 0]], dtype="uint8")
    inside = np.ones((1, 4), dtype="uint8")
    return nlcd, slope, gap, road, inside


def test_multipliers_applied():
    cfg = load_config()
    base = base_cost_per_m(cfg)
    cost, reason = build_cost(*_layers(), cfg)
    assert np.isclose(cost[0, 0], base * 1.0 * 1.0 * 1.0 * 0.8)   # crops, flat, near road
    assert np.isclose(cost[0, 1], base * 1.5 * 1.4 * 1.5)          # forest, 15% slope, GAP 3
    assert np.isclose(cost[0, 2], base * 3.0)                      # developed medium
    assert np.isinf(cost[0, 3]) and reason[0, 3] & B_LANDCOVER       # open water blocked


def test_blocked_cells():
    cfg = load_config()
    nlcd = np.full((1, 4), 71, dtype="uint8")
    slope = np.array([[5, 30, 5, 5]], dtype="float32")
    gap = np.array([[0, 0, 1, 2]], dtype="uint8")
    inside = np.array([[0, 1, 1, 1]], dtype="uint8")
    cost, reason = build_cost(nlcd, slope, gap, np.zeros((1, 4), "uint8"), inside, cfg)
    assert np.isinf(cost).all()
    assert reason[0, 0] & B_OUTSIDE and reason[0, 1] & B_SLOPE
    assert reason[0, 2] & B_PROTECTED and reason[0, 3] & B_PROTECTED


def test_sensitivity_scaling():
    cfg = load_config()
    low, high = multiplier_table(cfg, 0.5), multiplier_table(cfg, 1.5)
    assert np.isclose(low["landcover"][42], 1.25) and np.isclose(high["landcover"][42], 1.75)
    assert np.isclose(low["road"], 0.9) and np.isclose(high["road"], 0.7)
    assert low["landcover"][11] == "blocked" and high["protected"][1] == "blocked"
