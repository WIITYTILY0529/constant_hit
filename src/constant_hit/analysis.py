"""Reusable preprocessing and distance functions for the core analysis."""

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

EV_RANGE = (60, 125)
LA_RANGE = (-40, 60)

IN_PLAY = {
    "single", "double", "triple", "home_run", "field_out",
    "grounded_into_double_play", "double_play", "triple_play",
    "field_error", "fielders_choice", "fielders_choice_out", "force_out",
    "sac_fly", "sac_fly_double_play", "sac_bunt", "sac_bunt_double_play",
}


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Return valid in-play batted balls with year and spray-angle bucket."""
    result = df[df["events"].isin(IN_PLAY)].copy()
    result["year"] = pd.to_datetime(result["game_date"]).dt.year
    result["spray_angle"] = np.round(
        np.arctan((result["hc_x"] - 125.42) / (198.27 - result["hc_y"]))
        * 180
        / np.pi
        * 0.75,
        1,
    )

    spray = result["spray_angle"]
    result["angle_bucket"] = np.select(
        [spray.between(-45, -15, inclusive="left"),
         spray.between(-15, 15, inclusive="both"),
         spray.between(15, 45, inclusive="right")],
        ["left", "center", "right"],
        default=None,
    )

    result = result.dropna(
        subset=["launch_speed", "launch_angle", "angle_bucket", "batter"]
    )
    result = result[
        result["launch_speed"].between(*EV_RANGE)
        & result["launch_angle"].between(*LA_RANGE)
    ].copy()
    result["batter"] = result["batter"].astype(int)
    result["year"] = result["year"].astype(int)
    return result


def calculate_raw_dist_wasserstein(data1: np.ndarray, data2: np.ndarray) -> float:
    """Combine the marginal EV and launch-angle Wasserstein distances."""
    w_ev = wasserstein_distance(data1[:, 0], data2[:, 0])
    w_la = wasserstein_distance(data1[:, 1], data2[:, 1])
    return float(np.hypot(w_ev, w_la))
