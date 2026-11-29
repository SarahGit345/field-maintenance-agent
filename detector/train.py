"""Train the IsolationForest anomaly detector and report honest metrics.

Split is by unit (no unit appears in two sets):
  train 60%  -> fit scaler + IsolationForest on healthy rows only (RUL > 60)
  val   20%  -> pick the score threshold that maximises F1
  test  20%  -> final metrics, never used for any decision

Run: python -m detector.train
"""

import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from detector.data_loader import KEPT_SENSORS, load_cmapss
from detector.detect import ARTIFACT_PATH, anomaly_scores
from detector.features import FEATURE_COLS, MEAN_COLS, WINDOW, add_rolling_features

HEALTHY_RUL = 60
SEED = 42


def split_units(units: list[int], seed: int = SEED) -> dict[str, list[int]]:
    """Shuffle unit IDs and split them 60/20/20."""
    shuffled = np.random.default_rng(seed).permutation(sorted(units))
    n_train, n_val = int(0.6 * len(shuffled)), int(0.2 * len(shuffled))
    return {
        "train": sorted(shuffled[:n_train].tolist()),
        "val": sorted(shuffled[n_train : n_train + n_val].tolist()),
        "test": sorted(shuffled[n_train + n_val :].tolist()),
    }


def fit_detector(train_df: pd.DataFrame) -> dict:
    """Fit scaler + IsolationForest on healthy rows; also store the healthy baseline."""
    healthy = train_df[train_df["rul"] > HEALTHY_RUL]
    scaler = StandardScaler().fit(healthy[FEATURE_COLS])
    model = IsolationForest(n_estimators=200, random_state=SEED)
    model.fit(scaler.transform(healthy[FEATURE_COLS]))
    means = healthy[MEAN_COLS].mean()
    stds = healthy[MEAN_COLS].std().replace(0, 1e-9)
    return {
        "model": model,
        "scaler": scaler,
        "threshold": None,
        "window": WINDOW,
        "baseline_mean": {s: float(means[f"{s}_mean"]) for s in KEPT_SENSORS},
        "baseline_std": {s: float(stds[f"{s}_mean"]) for s in KEPT_SENSORS},
    }


def choose_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Return the score threshold with the highest F1."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])  # last P/R point has no threshold


def early_warning(df: pd.DataFrame) -> pd.DataFrame:
    """Per unit: RUL at the first alarm (= cycles of warning before failure)."""
    rows = []
    for unit, g in df.groupby("unit"):
        flagged = g[g["pred"] == 1]
        first = flagged["rul"].iloc[0] if len(flagged) else np.nan
        rows.append({"unit": unit, "warning_cycles": first})
    return pd.DataFrame(rows)


def main() -> None:
    start = time.perf_counter()
    df = add_rolling_features(load_cmapss()).dropna(subset=FEATURE_COLS)  # drop warm-up rows
    splits = split_units(df["unit"].unique().tolist())
    part = {name: df[df["unit"].isin(units)] for name, units in splits.items()}

    artifacts = fit_detector(part["train"])
    val_scores = anomaly_scores(artifacts, part["val"])
    artifacts["threshold"] = choose_threshold(part["val"]["anomaly"].to_numpy(), val_scores)
    artifacts["splits"] = splits
    val_f1 = f1_score(part["val"]["anomaly"], val_scores >= artifacts["threshold"])

    test = part["test"].copy()
    test["score"] = anomaly_scores(artifacts, test)
    test["pred"] = (test["score"] >= artifacts["threshold"]).astype(int)
    y, p = test["anomaly"], test["pred"]

    warn = early_warning(test)
    detected = warn["warning_cycles"].dropna()
    premature = int((detected > HEALTHY_RUL).sum())

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts, ARTIFACT_PATH)
    elapsed = time.perf_counter() - start

    print(f"Units: train={len(splits['train'])}  val={len(splits['val'])}  test={len(splits['test'])}")
    print(f"Threshold (chosen on val for max F1): {artifacts['threshold']:.4f}   val F1 = {val_f1:.3f}")
    print("\nTest set (held-out units, row level, anomaly = RUL <= 30):")
    print(f"  precision = {precision_score(y, p):.3f}")
    print(f"  recall    = {recall_score(y, p):.3f}")
    print(f"  F1        = {f1_score(y, p):.3f}")
    print("\nEarly warning (test units, first alarm):")
    print(f"  units alarmed = {len(detected)}/{len(warn)}")
    print(
        f"  avg cycles of warning before failure = {detected.mean():.1f}"
        f"  (median {detected.median():.0f})"
    )
    print(f"  first alarm while still healthy (RUL > {HEALTHY_RUL}) = {premature} unit(s)")
    print(f"\nSaved {ARTIFACT_PATH}  ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
