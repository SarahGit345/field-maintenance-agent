"""Translate C-MAPSS sensor names into field-equipment measurements.

SIMULATION: C-MAPSS sensors are turbofan engine signals. For the demo we
assign each one a plausible measurement of the same physical kind
(temperature -> temperature, pressure -> pressure, speed -> vibration/speed,
flow -> flow) on each equipment type. This lets the agent describe an anomaly
in words the maintenance manuals use. It is not a real physical mapping.
"""

from agent.schemas import SensorDeviation

SENSOR_MAP: dict[str, dict[str, str]] = {
    "Centrifugal pump": {
        "sensor_2": "seal chamber temperature",
        "sensor_3": "drive-end bearing temperature",
        "sensor_4": "non-drive-end bearing temperature",
        "sensor_7": "discharge pressure",
        "sensor_8": "shaft speed",
        "sensor_9": "drive-end bearing vibration",
        "sensor_11": "suction pressure",
        "sensor_12": "flow rate",
        "sensor_13": "non-drive-end bearing vibration",
        "sensor_14": "axial vibration",
        "sensor_15": "motor current",
        "sensor_17": "casing temperature",
        "sensor_20": "seal flush flow",
        "sensor_21": "lube oil flow",
    },
    "Reciprocating compressor": {
        "sensor_2": "suction temperature",
        "sensor_3": "cylinder discharge temperature",
        "sensor_4": "valve cover temperature",
        "sensor_7": "discharge pressure",
        "sensor_8": "driver speed",
        "sensor_9": "frame vibration",
        "sensor_11": "interstage pressure",
        "sensor_12": "gas flow",
        "sensor_13": "crosshead vibration",
        "sensor_14": "rod load",
        "sensor_15": "lube oil pressure",
        "sensor_17": "lube oil temperature",
        "sensor_20": "jacket water flow",
        "sensor_21": "packing vent flow",
    },
    "Separator": {
        "sensor_2": "inlet temperature",
        "sensor_3": "gas outlet temperature",
        "sensor_4": "oil outlet temperature",
        "sensor_7": "vessel pressure",
        "sensor_8": "gas outlet flow",
        "sensor_9": "oil level",
        "sensor_11": "demister differential pressure",
        "sensor_12": "oil outlet flow",
        "sensor_13": "interface level",
        "sensor_14": "water level",
        "sensor_15": "water outlet flow",
        "sensor_17": "pressure control valve position",
        "sensor_20": "level control valve position",
        "sensor_21": "oil content in water outlet",
    },
}


def describe(dev: SensorDeviation, equipment_type: str) -> str:
    """e.g. 'rising non-drive-end bearing temperature (z=+2.8)'."""
    name = SENSOR_MAP.get(equipment_type, {}).get(dev.sensor, dev.sensor)
    direction = "rising" if dev.z_score > 0 else "falling"
    return f"{direction} {name} (z={dev.z_score:+.1f})"


def build_query(top_sensors: list[SensorDeviation], equipment_type: str) -> str:
    """Retrieval query from the deviating sensors, without the z-scores."""
    parts = [describe(d, equipment_type).split(" (z=")[0] for d in top_sensors]
    return f"{', '.join(parts)} on {equipment_type.lower()}"
