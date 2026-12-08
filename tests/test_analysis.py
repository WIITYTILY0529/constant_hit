import numpy as np
import pandas as pd

from constant_hit.analysis import calculate_raw_dist_wasserstein, preprocess_data


def test_preprocess_and_distance():
    raw = pd.DataFrame(
        {
            "game_date": ["2024-04-01", "2024-04-02"],
            "batter": [1, 1],
            "events": ["single", "walk"],
            "hc_x": [125.42, 125.42],
            "hc_y": [180.0, 180.0],
            "launch_speed": [100.0, 90.0],
            "launch_angle": [20.0, 10.0],
        }
    )
    processed = preprocess_data(raw)
    assert len(processed) == 1
    assert processed.iloc[0]["angle_bucket"] == "center"

    a = np.array([[90.0, 10.0], [100.0, 20.0]])
    assert calculate_raw_dist_wasserstein(a, a) == 0.0
