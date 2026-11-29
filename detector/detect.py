"""Score recent readings of one unit and raise an AnomalyEvent if abnormal."""

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from agent.schemas import AnomalyEvent, SensorDeviation
from detector.data_loader import KEPT_SENSORS, equipment_for_unit
from detector.features import FEATURE_COLS, add_rolling_features

ARTIFACT_PATH = Path(__file__).resolve().parent / "artifacts" / "detector.joblib"


@lru_cache(maxsize=1)
def load_artifacts(path: Path = ARTIFACT_PATH) -> dict:
    """Load the trained model bundle (model, scaler, threshold, baseline)."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m detector.train")
    return joblib.load(path)


def anomaly_scores(artifacts: dict, features: pd.DataFrame) -> np.ndarray:
    """IsolationForest anomaly score in (0, 1]: ~0.5 is normal, near 1 is anomalous.

    sklearn's score_samples returns the *negative* of the score from the
    original IsolationForest paper, so we flip the sign back.
    """
    X = artifacts["scaler"].transform(features[FEATURE_COLS])
    return -artifacts["model"].score_samples(X)


def top_deviations(row: pd.Series, artifacts: dict, n: int = 3) -> list[SensorDeviation]:
    """The n sensors whose rolling mean is furthest (in std units) from healthy."""
    devs = []
    for s in KEPT_SENSORS:
        value = float(row[f"{s}_mean"])
        z = (value - artifacts["baseline_mean"][s]) / artifacts["baseline_std"][s]
        devs.append(SensorDeviation(sensor=s, value=round(value, 4), z_score=round(z, 2)))
    return sorted(devs, key=lambda d: abs(d.z_score), reverse=True)[:n]


def score(window_df: pd.DataFrame, artifacts: dict | None = None) -> AnomalyEvent | None:
    """Score the latest cycle in `window_df` (recent raw readings of ONE unit).

    Returns an AnomalyEvent if the score is at or above the trained threshold,
    otherwise None. Also returns None during warm-up (fewer than `window` readings).
    """
    artifacts = artifacts or load_artifacts()
    if window_df["unit"].nunique() != 1:
        raise ValueError("window_df must contain readings from exactly one unit")
    if len(window_df) < artifacts["window"]:
        return None

    feats = add_rolling_features(window_df, artifacts["window"])
    latest = feats.iloc[[-1]]
    s = float(anomaly_scores(artifacts, latest)[0])
    if s < artifacts["threshold"]:
        return None

    row = latest.iloc[0]
    unit = int(row["unit"])
    return AnomalyEvent(
        equipment_id=equipment_for_unit(unit),
        unit=unit,
        cycle=int(row["cycle"]),
        anomaly_score=round(min(max(s, 0.0), 1.0), 3),
        top_sensors=top_deviations(row, artifacts),
    )
