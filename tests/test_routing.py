import numpy as np

from src.routing import least_cost_routes


def test_route_goes_around_wall():
    cost = np.ones((9, 9))
    cost[0:8, 4] = np.inf            # wall with a gap at the bottom row
    out = least_cost_routes(cost, np.array([[0, 0]]), np.array([[0, 8]]), res=30.0)[0]
    path = out["path"]
    assert np.isfinite(out["cost"])
    assert all(np.isfinite(cost[r, c]) for r, c in path)
    assert any(r == 8 and c == 4 for r, c in path)     # passes through the gap
    # 8 diagonal-ish moves down and back up, longer than the 240 m straight line
    assert out["length_m"] > 8 * 30


def test_cheapest_not_nearest_substation():
    cost = np.ones((5, 21))
    cost[:, 3:8] = 50.0               # expensive band between the site and the near substation
    subs = np.array([[2, 0], [2, 20]])
    out = least_cost_routes(cost, subs, np.array([[2, 9]]), res=30.0)[0]
    assert out["src"] == 1            # far substation (11 cells) beats near one through the band
    assert np.isclose(out["cost"], 11 * 30.0)


def test_unreachable_site():
    cost = np.ones((5, 5))
    cost[:, 2] = np.inf
    out = least_cost_routes(cost, np.array([[0, 0]]), np.array([[0, 4]]), res=30.0)[0]
    assert out["path"] is None and np.isinf(out["cost"])
