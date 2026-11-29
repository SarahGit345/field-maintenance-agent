"""Agent tests. The LLM is a fake that returns pre-written drafts; HTTP calls go to
the mock SAP app in-process (FastAPI TestClient); RAG search returns fixed chunks.
So these tests need neither Ollama, a running server, nor the embedding model."""

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

import agent.graph as graph_module
from agent import tools
from agent.graph import build_graph
from agent.rules import expected_priority, validate_draft
from agent.schemas import SensorDeviation, WorkOrderDraft
from agent.sensor_map import build_query
from mock_sap.api import WORK_ORDERS, app

EVENT = {
    "equipment_id": "PUMP-101", "unit": 12, "cycle": 130, "anomaly_score": 0.61,  # moderate
    "top_sensors": [
        {"sensor": "sensor_4", "value": 1418.2, "z_score": 2.77},
        {"sensor": "sensor_9", "value": 9070.0, "z_score": 2.5},
        {"sensor": "sensor_12", "value": 520.6, "z_score": -2.61},
    ],
}
CHUNKS = [
    {"id": "pump::Bearing", "text": "Centrifugal pump: Bearing wear or failure ...", "equipment_type": "Centrifugal pump",
     "section": "Bearing wear or failure", "source": "centrifugal_pump.md", "score": 0.6},
    {"id": "pump::Misalignment", "text": "Centrifugal pump: Shaft misalignment ...", "equipment_type": "Centrifugal pump",
     "section": "Shaft misalignment", "source": "centrifugal_pump.md", "score": 0.5},
]


def make_draft(**overrides) -> WorkOrderDraft:
    fields = dict(
        equipment_id="PUMP-101", priority="2-High",  # criticality A + moderate score
        probable_cause="Bearing wear indicated by rising bearing temperature and vibration",
        recommended_action="Check lubricant, take an oil sample, plan bearing replacement",
        evidence_refs=["E1"], confidence="high",
    )
    return WorkOrderDraft(**{**fields, **overrides})


class FakeLLM:
    """Stands in for a chat model: returns the given drafts in order and records prompts."""

    def __init__(self, *drafts):
        self.drafts, self.prompts = list(drafts), []

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        self.prompts.append(messages[-1].content)
        return self.drafts.pop(0)


@pytest.fixture(autouse=True)
def fake_services(monkeypatch, tmp_path):
    client = TestClient(app)
    monkeypatch.setattr(tools, "get_client", lambda: client)
    monkeypatch.setattr(tools, "search_manuals", lambda query, eq_type, k=4: CHUNKS)
    monkeypatch.setattr(graph_module, "LOG_DIR", tmp_path)


def run(llm, event=EVENT):
    graph = build_graph(llm=llm, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "test"}}
    return graph, config, graph.invoke({"event": event, "tool_calls": []}, config)


# ---- rules and sensor mapping ------------------------------------------------

def test_priority_rule_table():
    assert expected_priority("A", 0.65) == "1-Emergency"
    assert expected_priority("A", 0.61) == "2-High"
    assert expected_priority("B", 0.61) == "3-Medium"
    assert expected_priority("B", 0.59) == "4-Low"


def test_validate_draft_catches_problems():
    equipment = {"EquipmentId": "PUMP-101", "Criticality": "A"}
    assert validate_draft(make_draft(), EVENT, equipment, ["E1", "E2"]) == []
    errors = validate_draft(
        make_draft(priority="4-Low", probable_cause="", evidence_refs=["E9"]), EVENT, equipment, ["E1", "E2"]
    )
    assert len(errors) == 3
    assert validate_draft(make_draft(), EVENT, None, ["E1"]) == ["Equipment PUMP-101 does not exist in SAP"]


def test_build_query_uses_field_terms():
    sensors = [SensorDeviation(**s) for s in EVENT["top_sensors"]]
    query = build_query(sensors, "Centrifugal pump")
    assert query == (
        "rising non-drive-end bearing temperature, rising drive-end bearing vibration, "
        "falling flow rate on centrifugal pump"
    )


# ---- workflow ----------------------------------------------------------------

def test_approved_draft_is_submitted_to_sap():
    graph, config, state = run(FakeLLM(make_draft()))
    assert "__interrupt__" in state  # paused for the engineer
    assert state["__interrupt__"][0].value["draft"]["priority"] == "2-High"

    state = graph.invoke(Command(resume={"approved": True, "reviewer": "eng", "comment": "ok"}), config)
    result = state["result"]
    assert result["status"] == "SUBMITTED"
    order = WORK_ORDERS[result["work_order_id"]]
    assert order["Status"] == "APPROVED" and order["ReviewedBy"] == "eng"
    assert [c["tool"] for c in state["tool_calls"]] == [
        "get_equipment", "get_history", "search_manuals", "create_work_order", "approve_work_order"
    ]


def test_invalid_draft_is_retried_once_with_errors():
    llm = FakeLLM(make_draft(priority="4-Low"), make_draft())
    _, _, state = run(llm)
    assert state["attempts"] == 2
    assert "__interrupt__" in state
    assert "priority must be 2-High" in llm.prompts[1]  # errors were fed back to the LLM


def test_gives_up_after_two_invalid_drafts():
    _, _, state = run(FakeLLM(make_draft(priority="4-Low"), make_draft(evidence_refs=[])))
    assert "__interrupt__" not in state
    assert state["result"]["status"] == "VALIDATION_FAILED"


def test_rejected_draft_is_logged_not_submitted(tmp_path):
    before = len(WORK_ORDERS)
    graph, config, _ = run(FakeLLM(make_draft()))
    state = graph.invoke(Command(resume={"approved": False, "reviewer": "eng", "comment": "wrong cause"}), config)
    assert state["result"]["status"] == "REJECTED"
    assert len(WORK_ORDERS) == before
    assert "wrong cause" in (tmp_path / "rejections.jsonl").read_text()


def test_unknown_equipment_stops_without_calling_llm():
    llm = FakeLLM()
    _, _, state = run(llm, {**EVENT, "equipment_id": "NOPE-999"})
    assert state["result"]["status"] == "VALIDATION_FAILED"
    assert llm.prompts == []
