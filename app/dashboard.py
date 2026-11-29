"""Approval dashboard: detect an anomaly, let the agent draft a work order, approve or reject it.

Needs the mock SAP service and Ollama running:
    python -m uvicorn mock_sap.api:app --reload
    python -m streamlit run app/dashboard.py

Pending drafts live in this browser session (the graph is paused at its
interrupt, held by an in-memory checkpointer). Approve/Reject resumes it.
"""

import sys
import uuid
from datetime import datetime
from pathlib import Path

# `streamlit run app/dashboard.py` puts app/ on the import path, not the project
# root, so add the root to be able to import agent/, detector/ and rag/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx
import pandas as pd
import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent.config import SAP_BASE_URL, llm_name
from agent.graph import LOG_DIR, append_jsonl, build_graph
from agent.sensor_map import SENSOR_MAP
from detector.data_loader import load_cmapss
from detector.detect import load_artifacts, score
from detector.features import add_rolling_features

st.set_page_config(page_title="Maintenance Approvals", layout="wide")


@st.cache_resource
def get_graph():
    """One compiled graph + checkpointer for the whole app (kept across reruns)."""
    return build_graph(checkpointer=InMemorySaver())


@st.cache_data
def get_data() -> pd.DataFrame:
    return load_cmapss()


def first_anomaly(unit: int):
    """Replay a unit cycle by cycle (like detector.simulator) and return the first event."""
    artifacts, df = load_artifacts(), get_data()
    unit_df = df[df["unit"] == unit].reset_index(drop=True)
    window = artifacts["window"]
    for i in range(len(unit_df)):
        event = score(unit_df.iloc[max(0, i - window + 1) : i + 1], artifacts)
        if event:
            return event
    return None


def sensor_chart(unit: int, event: dict, equipment_type: str) -> pd.DataFrame:
    """z-scores of the event's top sensors over time (10-cycle rolling mean vs healthy baseline)."""
    artifacts = load_artifacts()
    feats = add_rolling_features(get_data()[lambda d: d["unit"] == unit])
    feats = feats[feats["cycle"] <= event["cycle"]].set_index("cycle")
    chart = {}
    for d in event["top_sensors"]:
        s = d["sensor"]
        name = SENSOR_MAP.get(equipment_type, {}).get(s, s)
        chart[name] = (feats[f"{s}_mean"] - artifacts["baseline_mean"][s]) / artifacts["baseline_std"][s]
    return pd.DataFrame(chart)


if "pending" not in st.session_state:
    st.session_state.pending = {}  # run_id -> {"unit", "event", "config"}
    st.session_state.done = []  # finished runs, newest first

graph = get_graph()

# ---- sidebar: start a new run ------------------------------------------------
with st.sidebar:
    st.header("New anomaly")
    unit = st.number_input("C-MAPSS unit (1-100)", min_value=1, max_value=100, value=12)
    if st.button("Detect and draft work order", type="primary"):
        with st.spinner("Replaying sensor data ..."):
            event = first_anomaly(int(unit))
        if event is None:
            st.info(f"No anomaly detected for unit {unit}.")
        else:
            run_id = uuid.uuid4().hex[:8]
            config = {"configurable": {"thread_id": run_id}}
            try:
                with st.spinner(f"Agent drafting with {llm_name()} ..."):
                    state = graph.invoke({"event": event.model_dump(), "tool_calls": []}, config)
            except httpx.ConnectError:
                st.error(f"Mock SAP not reachable at {SAP_BASE_URL}. Start it with "
                         "`python -m uvicorn mock_sap.api:app --reload`.")
                st.stop()
            if "__interrupt__" in state:
                st.session_state.pending[run_id] = {"unit": int(unit), "event": event.model_dump(), "config": config}
                st.success(f"Draft ready for {event.equipment_id} (cycle {event.cycle}).")
            else:
                st.session_state.done.insert(0, {"run_id": run_id, "unit": int(unit), "result": state.get("result")})
                st.warning(f"No draft for approval: {state.get('result')}")
    st.caption("Data: NASA C-MAPSS (turbofan) as a stand-in for field sensors. Manuals are synthetic. SAP is a mock.")

# ---- main: pending drafts ------------------------------------------------------
st.title("Work order approvals")
pending = st.session_state.pending
if not pending:
    st.info("No pending drafts. Use the sidebar to detect an anomaly and draft a work order.")
else:
    labels = {rid: f"{p['event']['equipment_id']} - unit {p['unit']}, cycle {p['event']['cycle']} ({rid})"
              for rid, p in pending.items()}
    run_id = st.radio("Pending drafts", list(pending), format_func=labels.get)
    item = pending[run_id]
    values = graph.get_state(item["config"]).values
    draft, equipment, event = values["draft"], values["equipment"], values["event"]

    left, right = st.columns([3, 2])
    with left:
        st.subheader(f"{draft['equipment_id']}: {equipment['Description']}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Priority", draft["priority"])
        c2.metric("Anomaly score", event["anomaly_score"])
        c3.metric("Confidence", draft["confidence"])
        st.markdown(f"**Probable cause:** {draft['probable_cause']}")
        st.markdown(f"**Recommended action:** {draft['recommended_action']}")
        st.caption(f"Criticality {equipment['Criticality']} · {equipment['Location']} · "
                   f"retrieval query: “{values['query']}” · attempts: {values['attempts']}")

        st.markdown("**Evidence** (cited excerpts are marked ✓)")
        for c in values["evidence"]:
            mark = "✓" if c["label"] in draft["evidence_refs"] else " "
            with st.expander(f"{mark} {c['label']} · {c['section']} · similarity {c['score']}"):
                st.markdown(c["text"])
    with right:
        st.markdown("**Top deviating sensors** (z-score vs healthy baseline)")
        st.line_chart(sensor_chart(item["unit"], event, equipment["Type"]))
        history = values.get("history") or []
        st.markdown("**Maintenance history**")
        st.dataframe(pd.DataFrame(history) if history else pd.DataFrame({"": ["none"]}), hide_index=True)

    st.divider()
    reviewer = st.text_input("Reviewer", value="field.engineer")
    comment = st.text_input("Comment")
    b1, b2, _ = st.columns([1, 1, 4])
    decision = None
    if b1.button("Approve", type="primary"):
        decision = {"approved": True, "reviewer": reviewer, "comment": comment or None}
    if b2.button("Reject"):
        decision = {"approved": False, "reviewer": reviewer, "comment": comment or None}
    if decision:
        try:
            state = graph.invoke(Command(resume=decision), item["config"])
        except httpx.ConnectError:
            st.error(f"Mock SAP not reachable at {SAP_BASE_URL}.")
            st.stop()
        append_jsonl(LOG_DIR / "runs.jsonl", {
            "run_id": run_id, "time": datetime.now().isoformat(timespec="seconds"), "llm": llm_name(),
            "source": "dashboard", "event": event, "query": state.get("query"),
            "tool_calls": state.get("tool_calls"), "draft": draft, "attempts": state.get("attempts"),
            "decision": decision, "result": state.get("result"),
        })
        st.session_state.done.insert(0, {"run_id": run_id, "unit": item["unit"], "result": state.get("result")})
        del pending[run_id]
        st.rerun()

# ---- finished runs + what is in SAP --------------------------------------------
if st.session_state.done:
    st.subheader("Decided this session")
    st.dataframe(pd.DataFrame(st.session_state.done), hide_index=True)

with st.expander("Work orders in SAP (GET /odata/WorkOrderSet)"):
    try:
        orders = httpx.get(f"{SAP_BASE_URL}/odata/WorkOrderSet", timeout=5).json()["d"]["results"]
        st.dataframe(pd.DataFrame(orders) if orders else pd.DataFrame({"": ["no work orders yet"]}), hide_index=True)
    except httpx.HTTPError:
        st.caption(f"Mock SAP not reachable at {SAP_BASE_URL}.")
