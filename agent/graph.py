"""The LangGraph workflow: anomaly event -> validated, human-approved SAP work order.

    START -> load_context -> retrieve_evidence -> draft_work_order -> validate
                 |                                     ^                |
                 | (equipment not found)               +-- retry once --+ (errors)
                 v                                                      v
              give_up <------------------- (still errors) ------- human_approval  [interrupt]
                 |                                                      |
                END                                     submit (approve -> SAP / reject -> log) -> END
"""

import json
import operator
import time
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Callable, TypedDict

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from agent import tools
from agent.config import get_llm
from agent.rules import RULE_TABLE_TEXT, score_band, validate_draft
from agent.schemas import AnomalyEvent, WorkOrderDraft
from agent.sensor_map import build_query, describe

MAX_ATTEMPTS = 2  # first draft + one retry with the validation errors
LOG_DIR = Path(__file__).resolve().parents[1] / "logs"


class AgentState(TypedDict, total=False):
    event: dict  # AnomalyEvent as a dict
    equipment: dict | None
    history: list[dict]
    query: str
    evidence: list[dict]  # retrieved chunks, each with a short label "E1", "E2", ...
    draft: dict | None  # WorkOrderDraft as a dict
    validation_errors: list[str]
    attempts: int
    approval: dict | None  # {"approved": bool, "reviewer": str, "comment": str}
    result: dict | None
    # The reducer `operator.add` makes LangGraph append each node's new tool calls.
    tool_calls: Annotated[list[dict], operator.add]
    validation_history: Annotated[list[list[str]], operator.add]  # errors of every attempt


def append_jsonl(path: Path, record: dict) -> None:
    """Append one JSON record per line (easy to read back with pandas or jq)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


def _timed(name: str, fn: Callable, *args: Any) -> tuple[Any, dict]:
    """Call a tool and return (output, a log entry with the tool name, args and time)."""
    start = time.perf_counter()
    out = fn(*args)
    return out, {"tool": name, "args": [str(a) for a in args], "ms": round(1000 * (time.perf_counter() - start))}


SYSTEM_PROMPT = f"""You are a maintenance planner for oil and gas field equipment.
Draft ONE SAP Plant Maintenance work order for the anomaly described by the user.

Rules:
- Use ONLY the evidence excerpts provided (labelled E1, E2, ...). Do not use outside knowledge.
- probable_cause: start with the name of ONE fault mode, copied from the heading of the
  excerpt that best matches the deviating sensors ("<excerpt heading>: <one sentence>"),
  the sentence linking that fault mode to the sensors. Do not put the anomaly score, score band,
  priority or z-scores in probable_cause.
- recommended_action: concrete steps taken from that excerpt, without repeating yourself.
- evidence_refs: the labels of the excerpts you relied on, e.g. ["E1"].
- If the evidence only weakly matches the sensor pattern, set confidence to "low" and
  say in probable_cause that the evidence is weak.
- priority: apply this rule table exactly, using the equipment criticality and the score band
  given in the user message:
{RULE_TABLE_TEXT}
"""


def build_messages(state: AgentState) -> list:
    """The prompt for draft_work_order: system rules + this anomaly's context."""
    event, eq = AnomalyEvent(**state["event"]), state["equipment"]
    sensors = "\n".join(f"- {describe(d, eq['Type'])}" for d in event.top_sensors)
    history = "\n".join(f"- {h['Date']}: {h['Activity']} ({h['Finding']})" for h in state["history"]) or "- none"
    evidence = "\n\n".join(f"[{c['label']}] {c['text']}" for c in state["evidence"])
    user = f"""Equipment: {eq['EquipmentId']} - {eq['Description']} ({eq['Type']}), criticality {eq['Criticality']}, at {eq['Location']}
Anomaly score: {event.anomaly_score} (0-1, higher is more abnormal) -> score band: {score_band(event.anomaly_score)}
Sensors deviating most from the healthy baseline:
{sensors}

Maintenance history:
{history}

Evidence:
{evidence}"""
    if state.get("validation_errors"):
        errors = "\n".join(f"- {e}" for e in state["validation_errors"])
        user += f"\n\nYour previous draft was rejected by validation. Fix these problems:\n{errors}"
    return [SystemMessage(SYSTEM_PROMPT), HumanMessage(user)]


def build_graph(llm: BaseChatModel | None = None, checkpointer=None, require_approval: bool = True):
    """Compile the workflow. A checkpointer is required for the approval interrupt.

    require_approval=False ends the run after a valid draft (used by the evaluation,
    which measures drafts without a human and without submitting anything to SAP).
    """
    drafter = (llm or get_llm()).with_structured_output(WorkOrderDraft)

    def load_context(state: AgentState) -> dict:
        eq_id = state["event"]["equipment_id"]
        equipment, log1 = _timed("get_equipment", tools.get_equipment, eq_id)
        if equipment is None:
            return {"equipment": None, "tool_calls": [log1],
                    "validation_errors": [f"Equipment {eq_id} not found in SAP"]}
        history, log2 = _timed("get_history", tools.get_history, eq_id)
        return {"equipment": equipment, "history": history, "tool_calls": [log1, log2]}

    def retrieve_evidence(state: AgentState) -> dict:
        event, eq_type = AnomalyEvent(**state["event"]), state["equipment"]["Type"]
        query = build_query(event.top_sensors, eq_type)
        chunks, log = _timed("search_manuals", tools.search_manuals, query, eq_type)
        evidence = [{"label": f"E{i}", **c} for i, c in enumerate(chunks, start=1)]
        return {"query": query, "evidence": evidence, "tool_calls": [log]}

    def draft_work_order(state: AgentState) -> dict:
        attempts = state.get("attempts", 0) + 1
        try:
            draft = drafter.invoke(build_messages(state))
            return {"draft": draft.model_dump(), "attempts": attempts}
        except (OutputParserException, ValidationError) as exc:
            # The LLM answered, but not with a valid WorkOrderDraft: let validation retry once.
            # Other errors (e.g. Ollama not running) are real failures and are raised.
            return {"draft": None, "attempts": attempts,
                    "validation_errors": [f"LLM output was not a valid work order: {str(exc)[:300]}"]}

    def validate(state: AgentState) -> dict:
        if state.get("draft") is None:  # keep the parse error set by draft_work_order
            return {"validation_history": [state["validation_errors"]]}
        labels = [c["label"] for c in state["evidence"]]
        errors = validate_draft(WorkOrderDraft(**state["draft"]), state["event"], state["equipment"], labels)
        return {"validation_errors": errors, "validation_history": [errors]}

    def human_approval(state: AgentState) -> dict:
        # Pauses the graph here. run.py shows this payload to the engineer and later
        # resumes with Command(resume={"approved": ..., "reviewer": ..., "comment": ...}).
        decision = interrupt({
            "draft": state["draft"],
            "event": state["event"],
            "evidence": [{"label": c["label"], "section": c["section"], "score": c["score"]} for c in state["evidence"]],
        })
        return {"approval": decision}

    def submit(state: AgentState) -> dict:
        draft, approval = state["draft"], state["approval"]
        if not approval.get("approved"):
            append_jsonl(LOG_DIR / "rejections.jsonl", {
                "time": datetime.now().isoformat(timespec="seconds"),
                "event": state["event"], "draft": draft,
                "reviewer": approval.get("reviewer"), "comment": approval.get("comment"),
            })
            return {"result": {"status": "REJECTED", "comment": approval.get("comment")}}

        payload = {
            "EquipmentId": draft["equipment_id"],
            "Priority": draft["priority"],
            "ProbableCause": draft["probable_cause"],
            "RecommendedAction": draft["recommended_action"],
            "AnomalyScore": state["event"]["anomaly_score"],
            "CreatedBy": "maintenance-agent",
        }
        created, log1 = _timed("create_work_order", tools.create_work_order, payload)
        approved, log2 = _timed("approve_work_order", tools.approve_work_order,
                                created["WorkOrderId"], approval["reviewer"], approval.get("comment"))
        return {"result": {"status": "SUBMITTED", "work_order_id": approved["WorkOrderId"],
                           "sap_status": approved["Status"]},
                "tool_calls": [log1, log2]}

    def give_up(state: AgentState) -> dict:
        return {"result": {"status": "VALIDATION_FAILED", "errors": state.get("validation_errors", [])}}

    def after_load(state: AgentState) -> str:
        return "retrieve_evidence" if state.get("equipment") else "give_up"

    def after_validate(state: AgentState) -> str:
        if not state.get("validation_errors"):
            return "human_approval" if require_approval else END
        return "draft_work_order" if state["attempts"] < MAX_ATTEMPTS else "give_up"

    g = StateGraph(AgentState)
    for node in (load_context, retrieve_evidence, draft_work_order, validate, human_approval, submit, give_up):
        g.add_node(node.__name__, node)
    g.add_edge(START, "load_context")
    g.add_conditional_edges("load_context", after_load, ["retrieve_evidence", "give_up"])
    g.add_edge("retrieve_evidence", "draft_work_order")
    g.add_edge("draft_work_order", "validate")
    g.add_conditional_edges("validate", after_validate, ["human_approval", "draft_work_order", "give_up", END])
    g.add_edge("human_approval", "submit")
    g.add_edge("submit", END)
    g.add_edge("give_up", END)
    return g.compile(checkpointer=checkpointer)
