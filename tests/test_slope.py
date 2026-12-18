import numpy as np

from src.prepare import slope_percent


def test_tilted_plane_known_slope():
    res = 30.0
    rows, cols = np.mgrid[0:50, 0:60]
    # rises 0.12 m per m eastwards and 0.05 m per m southwards -> 13% slope
    dem = 0.12 * cols * res + 0.05 * rows * res
    s = slope_percent(dem, res)
    assert np.allclose(s, 13.0, atol=1e-4)


def test_flat_is_zero():
    assert np.all(slope_percent(np.full((10, 10), 2300.0), 30.0) == 0)
