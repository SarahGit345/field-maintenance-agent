"""Mock SAP Plant Maintenance (PM) service with OData-style endpoints.

Simulates the parts of SAP S/4HANA the agent needs:
  - Equipment master data           GET  /odata/EquipmentSet('{id}')
  - Maintenance history per asset   GET  /odata/EquipmentSet('{id}')/MaintenanceHistory
  - Maintenance work orders         GET/POST /odata/WorkOrderSet
  - Approve / reject a work order   POST /odata/WorkOrderSet('{id}')/Approve | /Reject

Run:  uvicorn mock_sap.api:app --reload
Docs: http://127.0.0.1:8000/docs
"""
from datetime import date, datetime
from typing import Literal, Optional
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Mock SAP PM OData Service", version="0.1.0")

# ---------------------------------------------------------------------------
# Seed data: a few field assets from an upstream oil & gas site
# ---------------------------------------------------------------------------
EQUIPMENT = {
    "PUMP-101": {"EquipmentId": "PUMP-101", "Description": "Crude transfer pump",
                 "Type": "Centrifugal pump", "Location": "Well Pad A",
                 "Criticality": "A", "InstalledOn": "2019-04-12"},
    "COMP-201": {"EquipmentId": "COMP-201", "Description": "Gas compressor",
                 "Type": "Reciprocating compressor", "Location": "Gathering Station 2",
                 "Criticality": "A", "InstalledOn": "2017-09-30"},
    "SEP-301":  {"EquipmentId": "SEP-301", "Description": "Three-phase separator",
                 "Type": "Separator", "Location": "Processing Unit 1",
                 "Criticality": "B", "InstalledOn": "2020-01-15"},
}

HISTORY = {
    "PUMP-101": [
        {"Date": "2025-11-03", "Activity": "Bearing replacement", "Finding": "High vibration on drive end"},
        {"Date": "2026-06-21", "Activity": "Seal inspection", "Finding": "Minor seal leak, monitored"},
    ],
    "COMP-201": [
        {"Date": "2026-02-10", "Activity": "Valve overhaul", "Finding": "Discharge valve wear"},
    ],
    "SEP-301": [],
}

WORK_ORDERS: dict[str, dict] = {}


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class WorkOrderCreate(BaseModel):
    EquipmentId: str
    Priority: Literal["1-Emergency", "2-High", "3-Medium", "4-Low"]
    ProbableCause: str = Field(min_length=3)
    RecommendedAction: str = Field(min_length=3)
    AnomalyScore: Optional[float] = Field(default=None, ge=0, le=1)
    CreatedBy: str = "maintenance-agent"


class WorkOrder(WorkOrderCreate):
    WorkOrderId: str
    Status: Literal["PENDING_APPROVAL", "APPROVED", "REJECTED"]
    CreatedAt: str
    ReviewedBy: Optional[str] = None
    ReviewComment: Optional[str] = None


class Review(BaseModel):
    Reviewer: str
    Comment: Optional[str] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _odata_list(items: list) -> dict:
    """Wrap a list the way OData v2 does: {"d": {"results": [...]}}."""
    return {"d": {"results": items}}


def _get_equipment(eq_id: str) -> dict:
    if eq_id not in EQUIPMENT:
        raise HTTPException(status_code=404, detail=f"Equipment {eq_id} not found")
    return EQUIPMENT[eq_id]


def _get_order(wo_id: str) -> dict:
    if wo_id not in WORK_ORDERS:
        raise HTTPException(status_code=404, detail=f"Work order {wo_id} not found")
    return WORK_ORDERS[wo_id]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/odata/EquipmentSet")
def list_equipment():
    return _odata_list(list(EQUIPMENT.values()))


@app.get("/odata/EquipmentSet('{eq_id}')")
def get_equipment(eq_id: str):
    return {"d": _get_equipment(eq_id)}


@app.get("/odata/EquipmentSet('{eq_id}')/MaintenanceHistory")
def get_history(eq_id: str):
    _get_equipment(eq_id)
    return _odata_list(HISTORY.get(eq_id, []))


@app.get("/odata/WorkOrderSet")
def list_work_orders(status: Optional[str] = None):
    orders = list(WORK_ORDERS.values())
    if status:
        orders = [o for o in orders if o["Status"] == status]
    return _odata_list(orders)


@app.post("/odata/WorkOrderSet", status_code=201)
def create_work_order(body: WorkOrderCreate):
    _get_equipment(body.EquipmentId)
    wo_id = f"WO-{date.today():%Y%m%d}-{uuid4().hex[:6].upper()}"
    order = WorkOrder(**body.model_dump(), WorkOrderId=wo_id,
                      Status="PENDING_APPROVAL",
                      CreatedAt=datetime.now().isoformat(timespec="seconds"))
    WORK_ORDERS[wo_id] = order.model_dump()
    return {"d": WORK_ORDERS[wo_id]}


@app.post("/odata/WorkOrderSet('{wo_id}')/Approve")
def approve(wo_id: str, review: Review):
    return _review(wo_id, review, "APPROVED")


@app.post("/odata/WorkOrderSet('{wo_id}')/Reject")
def reject(wo_id: str, review: Review):
    return _review(wo_id, review, "REJECTED")


def _review(wo_id: str, review: Review, new_status: str) -> dict:
    order = _get_order(wo_id)
    if order["Status"] != "PENDING_APPROVAL":
        raise HTTPException(status_code=409, detail=f"Work order already {order['Status']}")
    order.update(Status=new_status, ReviewedBy=review.Reviewer, ReviewComment=review.Comment)
    return {"d": order}
