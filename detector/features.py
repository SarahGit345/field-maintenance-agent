"""Rolling-window features: smooth out sensor noise so trends stand out."""

import pandas as pd

from detector.data_loader import KEPT_SENSORS

WINDOW = 10
MEAN_COLS = [f"{s}_mean" for s in KEPT_SENSORS]
FEATURE_COLS = [f"{s}_{stat}" for s in KEPT_SENSORS for stat in ("mean", "std")]


def add_rolling_features(df: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """Add a rolling mean and std per sensor, computed separately for each unit.

    Warm-up: the first `window - 1` cycles of each unit have no full window,
    so their features are NaN. Callers drop or skip those rows; a std computed
    from only 1-3 readings looks unlike anything healthy and causes false alarms.
    """
    df = df.sort_values(["unit", "cycle"]).copy()
    rolling = df.groupby("unit")[KEPT_SENSORS].rolling(window, min_periods=window)
    means = rolling.mean().reset_index(level=0, drop=True)
    stds = rolling.std().reset_index(level=0, drop=True)
    for s in KEPT_SENSORS:
        df[f"{s}_mean"] = means[s]
        df[f"{s}_std"] = stds[s]
    return df
