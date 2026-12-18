import geopandas as gpd
import numpy as np
from shapely.geometry import LineString, Point

from src.routing import site_metrics
from src.validate import deviation_metrics


def test_detour_and_cost_ratio():
    sites = gpd.GeoDataFrame({"site_id": ["A"], "group": ["c"], "name": [None]}, geometry=[Point(0, 0)])
    subs = gpd.GeoDataFrame({"sub_id": ["S0", "S1"]}, geometry=[Point(3000, 0), Point(0, 4000)])
    routes = [dict(src=1, cost=12000.0, length_m=5000.0, path=None)]
    df = site_metrics(sites, subs, routes, base_per_m=2.0)
    r = df.iloc[0]
    assert r.nearest_substation == "S0" and r.route_substation == "S1"
    assert r.different_substation
    assert np.isclose(r.straight_line_km, 4.0) and np.isclose(r.route_km, 5.0)
    assert np.isclose(r.detour_ratio, 1.25)
    assert np.isclose(r.naive_cost, 8000.0) and np.isclose(r.cost_ratio, 1.5)


def test_deviation_parallel_lines():
    pred = LineString([(0, 0), (1000, 0)])
    actual = LineString([(0, 100), (1000, 100)])
    m = deviation_metrics(pred, actual, spacing=100, within=250)
    assert np.isclose(m["mean_deviation_m"], 100.0)
    assert m["share_within"] == 1.0
    assert np.isclose(m["length_ratio"], 1.0)


def test_deviation_partial_overlap():
    pred = LineString([(0, 0), (1000, 0)])
    actual = LineString([(0, 0), (500, 0), (500, 1000)])
    m = deviation_metrics(pred, actual, spacing=100, within=250)
    # samples at 0..1000 step 100: 0..500 on the line, 600..1000 are 100..500 m away
    assert np.isclose(m["mean_deviation_m"], (100 + 200 + 300 + 400 + 500) / 11)
    assert np.isclose(m["share_within"], 8 / 11)
    assert np.isclose(m["length_ratio"], 1000 / 1500)
