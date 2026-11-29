"""Pydantic data models shared between the detector and the agent."""

from typing import Literal

from pydantic import BaseModel, Field

Priority = Literal["1-Emergency", "2-High", "3-Medium", "4-Low"]  # SAP PM priorities


class SensorDeviation(BaseModel):
    """One sensor that is far from its healthy baseline."""

    sensor: str
    value: float  # latest 10-cycle rolling mean of this sensor
    z_score: float  # (value - healthy mean) / healthy std


class AnomalyEvent(BaseModel):
    """Raised by the detector when a reading looks abnormal."""

    equipment_id: str
    unit: int
    cycle: int
    anomaly_score: float = Field(ge=0, le=1)
    top_sensors: list[SensorDeviation] = Field(min_length=1, max_length=3)


class WorkOrderDraft(BaseModel):
    """What the LLM must return (structured output). Field descriptions are sent to the LLM."""

    equipment_id: str = Field(description="Equipment ID from the anomaly event, e.g. PUMP-101")
    priority: Priority = Field(description="Priority from the priority rule table")
    probable_cause: str = Field(description="Most likely fault mode, supported by the evidence")
    recommended_action: str = Field(description="Concrete maintenance steps taken from the evidence")
    evidence_refs: list[str] = Field(description="Labels of the evidence excerpts used, e.g. ['E1', 'E2']")
    confidence: Literal["high", "medium", "low"] = Field(
        description="'low' if the evidence only weakly matches the sensor pattern"
    )
