import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "w2d_stability"))
import w2d_stability as ws  # noqa: E402

K = 20


def make_cells(shift_sd, spread, seed):
    """Cells with 4 seasons of 2D points; season 2 and 4 shifted by the cell's `shift_sd`."""
    rng = np.random.default_rng(seed)
    cells = []
    for i, (d, s) in enumerate(zip(shift_sd, spread)):
        pts = [rng.normal(0, s, (40, 2)) + (d if season % 2 else 0) for season in range(4)]
        cells.append({"zone": 3, "quad": "q", "p1": pts[0], "p2": pts[1], "p3": pts[2], "p4": pts[3]})
    return cells


def run(cells, nb=30):
    obs = ws.pd.DataFrame([{"zone": c["zone"], "quad": c["quad"],
                            "w_a": ws.fixed_k_w2d(c["p1"], c["p2"], K, np.random.default_rng(i)),
                            "w_b": ws.fixed_k_w2d(c["p3"], c["p4"], K, np.random.default_rng(10_000 + i))}
                           for i, c in enumerate(cells)])
    ws.init_worker(cells)
    null = np.array([ws.null_replicate((rep, K))[3] for rep in range(nb)])
    return ws.corr_table(obs)[3], null


def test_no_change_spread_only_matches_null():
    # No batter changes, but spread differs by batter: W2Ds correlate, and the null reproduces it.
    n = 60
    r_obs, null = run(make_cells(np.zeros(n), np.linspace(0.5, 2.0, n), 1))
    assert null.mean() > 0.5
    assert np.mean(null >= r_obs) > 0.02


def test_persistent_change_exceeds_null():
    # Same spread for everyone, but each batter's shift size persists across both pairs.
    n = 60
    r_obs, null = run(make_cells(np.linspace(0, 1.5, n), np.ones(n), 2))
    assert r_obs > np.percentile(null, 95)


def test_centered_removes_zone_means():
    df = ws.pd.DataFrame({"zone": [1, 1, 2, 2], "quad": "q", "w": [1.0, 3.0, 10.0, 12.0]})
    assert np.allclose(ws.centered(df, "w"), [-1, 1, -1, 1])


def test_nonpersistent_change_falls_below_null():
    # Changes happen, but their size in one pair says nothing about the next pair.
    n = 60
    rng = np.random.default_rng(3)
    cells = make_cells(np.zeros(n), np.linspace(0.5, 2.0, n), 4)
    for c in cells:
        c["p2"] = c["p2"] + rng.uniform(0, 1.5)
        c["p4"] = c["p4"] + rng.uniform(0, 1.5)
    r_obs, null = run(cells)
    assert r_obs < np.percentile(null, 5)


def test_group_cells_merge_adjacent_zones():
    pts = {1: np.zeros((30, 2)), 2: np.ones((25, 2))}
    data = {y: {(7, "R"): pts} for y in range(2021, 2026)}
    cells = ws.build_cells(data, 50, unit="group")
    g4 = [c for c in cells if c["zone"] == 4]  # G4 = zones 2&1
    assert len(cells) == 2 * 1 and len(g4) == 2 and len(g4[0]["p1"]) == 55
    assert ws.build_cells(data, 50, unit="zone") == []
