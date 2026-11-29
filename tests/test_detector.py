"""Detector tests. They use small synthetic data, so they run without the real
C-MAPSS file or a trained model (data/raw and artifacts are not committed)."""

import numpy as np
import pandas as pd
import pytest

from agent.schemas import AnomalyEvent
from detector.data_loader import KEPT_SENSORS, SENSOR_COLS, equipment_for_unit, load_cmapss
from detector.detect import score
from detector.features import FEATURE_COLS, add_rolling_features
from detector.train import fit_detector, split_units


def _write_raw_file(path, cycles_per_unit: dict[int, int]) -> None:
    """Write a file in the raw C-MAPSS format: unit, cycle, 3 settings, 21 sensors."""
    rng = np.random.default_rng(0)
    lines = []
    for unit, n in cycles_per_unit.items():
        for cycle in range(1, n + 1):
            values = [unit, cycle, 0.0, 0.0, 100.0, *rng.normal(100, 1, len(SENSOR_COLS))]
            lines.append(" ".join(str(v) for v in values))
    path.write_text("\n".join(lines) + "\n")


def _synthetic_units(n_units: int = 4, n_cycles: int = 120) -> pd.DataFrame:
    """Sensors are noise around 0, drifting upward over the last 30 cycles."""
    rng = np.random.default_rng(1)
    rows = []
    for unit in range(1, n_units + 1):
        for cycle in range(1, n_cycles + 1):
            rul = n_cycles - cycle
            drift = max(0, 30 - rul) * 0.5
            row = {"unit": unit, "cycle": cycle, "rul": rul}
            row.update({s: rng.normal(drift, 1) for s in KEPT_SENSORS})
            rows.append(row)
    return pd.DataFrame(rows)


def test_loader_labels_rul_and_anomaly(tmp_path):
    raw = tmp_path / "train.txt"
    _write_raw_file(raw, {1: 50, 2: 40})
    df = load_cmapss(raw)

    assert len(df) == 90
    assert "sensor_1" not in df.columns and "sensor_2" in df.columns
    unit1 = df[df["unit"] == 1]
    assert unit1["rul"].iloc[0] == 49 and unit1["rul"].iloc[-1] == 0
    # RUL <= 30 is anomalous: the last 31 cycles of each unit
    assert unit1["anomaly"].sum() == 31
    assert df.loc[(df["unit"] == 1) & (df["rul"] == 31), "anomaly"].item() == 0
    assert df.loc[(df["unit"] == 1) & (df["rul"] == 30), "anomaly"].item() == 1


def test_equipment_mapping():
    assert equipment_for_unit(1) == "PUMP-101"
    assert equipment_for_unit(33) == "PUMP-101"
    assert equipment_for_unit(34) == "COMP-201"
    assert equipment_for_unit(67) == "SEP-301"
    assert equipment_for_unit(100) == "SEP-301"


def test_rolling_features_have_warmup_then_values():
    df = add_rolling_features(_synthetic_units(n_units=2, n_cycles=20), window=10)
    unit1 = df[df["unit"] == 1]
    assert unit1[FEATURE_COLS].iloc[:9].isna().all().all()  # warm-up
    assert unit1[FEATURE_COLS].iloc[9:].notna().all().all()


def test_split_by_unit_has_no_overlap():
    splits = split_units(list(range(1, 101)))
    sets = [set(v) for v in splits.values()]
    assert [len(s) for s in sets] == [60, 20, 20]
    assert set.union(*sets) == set(range(1, 101))
    assert sum(len(s) for s in sets) == 100


@pytest.fixture
def artifacts():
    df = add_rolling_features(_synthetic_units()).dropna(subset=FEATURE_COLS)
    return fit_detector(df)


def test_detect_returns_event_with_correct_shape(artifacts):
    artifacts["threshold"] = 0.0  # force an alarm
    window = _synthetic_units(n_units=1).tail(10)
    event = score(window, artifacts)

    assert isinstance(event, AnomalyEvent)
    assert event.equipment_id == "PUMP-101"
    assert event.unit == 1 and event.cycle == 120
    assert 0 <= event.anomaly_score <= 1
    assert len(event.top_sensors) == 3
    zs = [abs(d.z_score) for d in event.top_sensors]
    assert zs == sorted(zs, reverse=True)  # most deviating first


def test_detect_returns_none_below_threshold_or_in_warmup(artifacts):
    artifacts["threshold"] = 1.01  # scores are <= 1, so never alarms
    assert score(_synthetic_units(n_units=1).tail(10), artifacts) is None

    artifacts["threshold"] = 0.0
    assert score(_synthetic_units(n_units=1).head(5), artifacts) is None  # warm-up


def test_degraded_unit_scores_higher_than_healthy(artifacts):
    from detector.detect import anomaly_scores

    unit = add_rolling_features(_synthetic_units(n_units=1))
    healthy, failing = unit.iloc[[50]], unit.iloc[[-1]]
    assert anomaly_scores(artifacts, failing)[0] > anomaly_scores(artifacts, healthy)[0]
