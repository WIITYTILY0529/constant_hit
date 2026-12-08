import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "zone_groups"))
import zone_group_w2d as zg  # noqa: E402


def test_cauchy_combine_bounds_and_uniform_null():
    assert abs(zg.cauchy_combine([0.5, 0.5]) - 0.5) < 1e-12
    assert zg.cauchy_combine([1e-6, 0.9]) < 0.01
    rng = np.random.default_rng(0)
    p = np.array([zg.cauchy_combine(rng.uniform(size=4)) for _ in range(20000)])
    assert abs((p < 0.05).mean() - 0.05) < 0.01  # valid size under independent uniform p


def test_bh_matches_hand_calculation():
    q = zg.bh([0.01, 0.04, 0.03, 0.5])
    np.testing.assert_allclose(q, [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.5])


def test_groups_overlap_by_one_zone():
    for g in (1, 2, 3):
        assert len(set(zg.GROUPS[g]) & set(zg.GROUPS[g + 1])) == 1


def test_left_handed_zones_are_mirrored(tmp_path):
    month = tmp_path / "2021" / "05"
    month.mkdir(parents=True)
    # one ball to the left-field line (field zone 1) per batting side
    pd.DataFrame({
        "game_type": ["R", "R", "S"], "batter": [1, 2, 3], "stand": ["R", "L", "R"],
        "des": ["single", "single", "single"], "launch_speed": [90.0, 90.0, 90.0],
        "launch_angle": [10, 10, 10], "hc_x": [40.0, 40.0, 40.0], "hc_y": [120.0, 120.0, 120.0],
    }).to_parquet(month / "statcast_2021_05.parquet")
    df = zg.load_season(tmp_path, 2021).set_index("batter")
    assert df.loc[1, "zone"] == 1  # right-handed: left field is the pull line
    assert df.loc[2, "zone"] == 5  # left-handed: left field is the opposite-field line
    assert 3 not in df.index        # spring training removed


def test_emd_matches_pot():
    import ot
    rng = np.random.default_rng(0)
    for _ in range(20):
        a, b = rng.normal(size=(100, 2)), rng.normal(size=(100, 2)) * 2
        expected = ot.emd2(np.full(100, 0.01), np.full(100, 0.01), ot.dist(a, b, metric="euclidean"))
        assert abs(zg.emd(a, b) - expected) < 1e-9


def test_cauchy_cap_prevents_collapse():
    assert zg.cauchy_combine([0.005, 1.0]) < 0.02


def test_predictive_p_is_calibrated_for_lognormal_draws():
    rng = np.random.default_rng(1)
    p = np.array([zg.predictive_p(rng.lognormal(0, 0.3), rng.lognormal(0, 0.3, size=80)) for _ in range(4000)])
    assert abs((p < 0.05).mean() - 0.05) < 0.012


def test_mvn_min_p_limits():
    groups = [1, 2, 3]
    p = {1: 0.01, 2: 0.5, 3: 0.5}
    indep = zg.mvn_min_p_adjust(p, np.eye(3), groups)[1]
    assert abs(indep - (1 - 0.99 ** 3)) < 1e-3          # Sidak when independent
    same = zg.mvn_min_p_adjust(p, np.full((3, 3), 0.999), groups)[1]
    assert same < 0.013                                 # close to the raw p when identical
    assert zg.mvn_min_p_adjust({1: 0.2}, np.ones((1, 1)), [1])[1] == 0.2
