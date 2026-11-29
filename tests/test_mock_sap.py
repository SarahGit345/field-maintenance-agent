from fastapi.testclient import TestClient

from mock_sap.api import app

client = TestClient(app)


def test_get_equipment_and_history():
    r = client.get("/odata/EquipmentSet('PUMP-101')")
    assert r.status_code == 200
    assert r.json()["d"]["Criticality"] == "A"

    r = client.get("/odata/EquipmentSet('PUMP-101')/MaintenanceHistory")
    assert len(r.json()["d"]["results"]) == 2


def test_unknown_equipment_returns_404():
    assert client.get("/odata/EquipmentSet('NOPE')").status_code == 404


def test_work_order_lifecycle():
    r = client.post("/odata/WorkOrderSet", json={
        "EquipmentId": "PUMP-101",
        "Priority": "2-High",
        "ProbableCause": "Bearing wear indicated by rising vibration",
        "RecommendedAction": "Inspect drive-end bearing within 48 hours",
        "AnomalyScore": 0.91,
    })
    assert r.status_code == 201
    wo = r.json()["d"]
    assert wo["Status"] == "PENDING_APPROVAL"

    r = client.post(f"/odata/WorkOrderSet('{wo['WorkOrderId']}')/Approve",
                    json={"Reviewer": "field.engineer", "Comment": "Go ahead"})
    assert r.json()["d"]["Status"] == "APPROVED"

    # Cannot review twice
    r = client.post(f"/odata/WorkOrderSet('{wo['WorkOrderId']}')/Reject",
                    json={"Reviewer": "someone"})
    assert r.status_code == 409


def test_invalid_priority_rejected():
    r = client.post("/odata/WorkOrderSet", json={
        "EquipmentId": "PUMP-101", "Priority": "urgent",
        "ProbableCause": "x" * 5, "RecommendedAction": "y" * 5,
    })
    assert r.status_code == 422
