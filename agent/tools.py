"""Tools the agent uses: SAP PM OData calls (via httpx) and manual search (RAG)."""

from functools import lru_cache

import httpx

from agent.config import SAP_BASE_URL


@lru_cache(maxsize=1)
def get_client() -> httpx.Client:
    """HTTP client for the SAP service. Tests replace this with a FastAPI TestClient."""
    return httpx.Client(base_url=SAP_BASE_URL, timeout=10)


def get_equipment(equipment_id: str) -> dict | None:
    """GET /odata/EquipmentSet('{id}') -> equipment master data, or None if not found."""
    r = get_client().get(f"/odata/EquipmentSet('{equipment_id}')")
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.json()["d"]


def get_history(equipment_id: str) -> list[dict]:
    """GET /odata/EquipmentSet('{id}')/MaintenanceHistory -> past maintenance records."""
    r = get_client().get(f"/odata/EquipmentSet('{equipment_id}')/MaintenanceHistory")
    r.raise_for_status()
    return r.json()["d"]["results"]


def create_work_order(payload: dict) -> dict:
    """POST /odata/WorkOrderSet -> new work order with status PENDING_APPROVAL."""
    r = get_client().post("/odata/WorkOrderSet", json=payload)
    r.raise_for_status()
    return r.json()["d"]


def approve_work_order(work_order_id: str, reviewer: str, comment: str | None) -> dict:
    """POST /odata/WorkOrderSet('{id}')/Approve -> work order with status APPROVED."""
    r = get_client().post(
        f"/odata/WorkOrderSet('{work_order_id}')/Approve",
        json={"Reviewer": reviewer, "Comment": comment},
    )
    r.raise_for_status()
    return r.json()["d"]


def search_manuals(query: str, equipment_type: str | None, k: int = 4) -> list[dict]:
    """RAG tool: the k most relevant manual chunks for this query and equipment type."""
    from rag.retriever import search  # imported lazily: loads the embedding model

    return [c.model_dump() for c in search(query, equipment_type, k)]
