"""Two-dimensional Wasserstein distance utilities."""

import numpy as np
import ot


def standardize_points(ev, la, ev_mean, ev_std, la_mean, la_std) -> np.ndarray:
    ev_values = np.asarray(ev)
    la_values = np.asarray(la)
    x = (ev_values - ev_mean) / ev_std if ev_std > 0 else ev_values * 0
    y = (la_values - la_mean) / la_std if la_std > 0 else la_values * 0
    return np.column_stack([x, y])


def wasserstein_2d(points_a: np.ndarray, points_b: np.ndarray) -> float:
    if len(points_a) == 0 or len(points_b) == 0:
        raise ValueError("Both samples must contain at least one point")
    costs = ot.dist(points_a, points_b, metric="euclidean")
    weights_a = np.ones(len(points_a)) / len(points_a)
    weights_b = np.ones(len(points_b)) / len(points_b)
    return float(ot.emd2(weights_a, weights_b, costs))
