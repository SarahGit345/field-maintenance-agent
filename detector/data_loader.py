"""Load NASA C-MAPSS FD001 and label each row as healthy or anomalous.

C-MAPSS is simulated turbofan engine data. We use it as a stand-in for field
equipment sensors, and map engine units onto our demo equipment IDs.
"""

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "train_FD001.txt"

ANOMALY_RUL = 30  # a row is "anomalous" if the unit fails within 30 cycles

SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", "op_setting_1", "op_setting_2", "op_setting_3", *SENSOR_COLS]

# These sensors barely change in FD001, so they carry no information.
DROPPED_SENSORS = [f"sensor_{i}" for i in (1, 5, 6, 10, 16, 18, 19)]
KEPT_SENSORS = [s for s in SENSOR_COLS if s not in DROPPED_SENSORS]


def equipment_for_unit(unit: int) -> str:
    """Demo mapping (a simulation): engine units -> field equipment IDs."""
    if unit <= 33:
        return "PUMP-101"
    if unit <= 66:
        return "COMP-201"
    return "SEP-301"


def load_cmapss(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the raw file, add RUL, the anomaly label and the equipment ID."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Download C-MAPSS and place train_FD001.txt there."
        )
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    df = df.drop(columns=DROPPED_SENSORS)
    # Remaining useful life = cycles left before this unit's last recorded cycle.
    df["rul"] = df.groupby("unit")["cycle"].transform("max") - df["cycle"]
    df["anomaly"] = (df["rul"] <= ANOMALY_RUL).astype(int)
    df["equipment_id"] = df["unit"].map(equipment_for_unit)
    return df
