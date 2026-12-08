import numpy as np

from spray_w2d import standardize_points, wasserstein_2d, zones_for_side


def test_identical_distributions_have_zero_distance():
    points = standardize_points([90, 100], [10, 20], 95, 5, 15, 5)
    assert wasserstein_2d(points, points) == 0.0


def test_side_zones_respect_batter_stance():
    assert zones_for_side("L", "pull") == [4, 5]
    assert zones_for_side("R", "pull") == [1, 2]
    assert zones_for_side("L", "center") == [3]
