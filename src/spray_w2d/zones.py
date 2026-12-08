"""Spray-angle and field-side definitions."""

import numpy as np
import pandas as pd

SPRAY_BINS = [-45, -27, -9, 9, 27, 45]
SPRAY_LABELS = [1, 2, 3, 4, 5]


def add_spray_zones(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["spray_angle"] = np.round(
        np.degrees(np.arctan((result["hc_x"] - 125.42) / (198.27 - result["hc_y"])))
        * 0.75,
        1,
    )
    result["spray_zone"] = pd.cut(
        result["spray_angle"],
        bins=SPRAY_BINS,
        labels=SPRAY_LABELS,
        include_lowest=True,
    )
    return result


def zones_for_side(stand: str, side: str) -> list[int]:
    if side == "center":
        return [3]
    if side == "pull":
        return [4, 5] if stand == "L" else [1, 2]
    if side == "oppo":
        return [1, 2] if stand == "L" else [4, 5]
    raise ValueError(f"Unknown side: {side}")
