"""Replay one unit cycle by cycle, as if readings arrived live.

Run: python -m detector.simulator --unit 12 [--delay 0.05]
"""

import argparse
import time

from agent.schemas import AnomalyEvent
from detector.data_loader import load_cmapss
from detector.detect import load_artifacts, score


def replay(unit: int, delay: float = 0.0, artifacts: dict | None = None) -> AnomalyEvent | None:
    """Feed the last `window` readings to the detector each cycle; stop at the first anomaly."""
    artifacts = artifacts or load_artifacts()
    df = load_cmapss()
    unit_df = df[df["unit"] == unit].reset_index(drop=True)
    if unit_df.empty:
        raise ValueError(f"Unit {unit} not in dataset (valid: 1-{df['unit'].max()})")

    split = next((k for k, v in artifacts.get("splits", {}).items() if unit in v), "unknown")
    window = artifacts["window"]
    equipment = unit_df["equipment_id"].iloc[0]
    print(f"Replaying unit {unit} ({equipment}, {len(unit_df)} cycles, {split} split)")

    for i in range(len(unit_df)):
        recent = unit_df.iloc[max(0, i - window + 1) : i + 1]
        event = score(recent, artifacts)
        if event:
            rul = int(unit_df["rul"].iloc[i])
            print(
                f"\nANOMALY at cycle {event.cycle} (score {event.anomaly_score}, "
                f"threshold {artifacts['threshold']:.3f}); "
                f"actual cycles left before failure: {rul}"
            )
            for d in event.top_sensors:
                print(f"  {d.sensor:<10} value={d.value:<10} z={d.z_score:+.2f}")
            return event
        if (i + 1) % 25 == 0:
            print(f"  cycle {i + 1}: normal")
        time.sleep(delay)

    print("No anomaly detected for this unit.")
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay one C-MAPSS unit as a live stream.")
    parser.add_argument("--unit", type=int, required=True)
    parser.add_argument("--delay", type=float, default=0.0, help="seconds between cycles")
    args = parser.parse_args()
    replay(args.unit, args.delay)


if __name__ == "__main__":
    main()
