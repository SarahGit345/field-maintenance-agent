"""End-to-end demo: detect an anomaly on one unit, run the agent, approve in the terminal.

Needs the mock SAP service running (terminal 1):
    python -m uvicorn mock_sap.api:app --reload
Then (terminal 2):
    python -m agent.run --unit 12
"""

import argparse
import time
import uuid
from datetime import datetime

import httpx
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent.config import SAP_BASE_URL, llm_name
from agent.graph import LOG_DIR, append_jsonl, build_graph
from detector.simulator import replay


def show_draft(payload: dict) -> None:
    d = payload["draft"]
    print("\n" + "=" * 70)
    print(f"DRAFT WORK ORDER for {d['equipment_id']}   priority {d['priority']}   confidence {d['confidence']}")
    print("=" * 70)
    print(f"Probable cause:     {d['probable_cause']}")
    print(f"Recommended action: {d['recommended_action']}")
    print("Evidence cited:")
    for e in payload["evidence"]:
        mark = "*" if e["label"] in d["evidence_refs"] else " "
        print(f"  {mark} {e['label']}  {e['section']}  (similarity {e['score']})")
    print("=" * 70)


def ask_engineer(default_reviewer: str) -> dict:
    answer = input("Approve this work order? [y/n]: ").strip().lower()
    comment = input("Comment (optional): ").strip() or None
    reviewer = input(f"Reviewer [{default_reviewer}]: ").strip() or default_reviewer
    return {"approved": answer.startswith("y"), "reviewer": reviewer, "comment": comment}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the field maintenance agent on one C-MAPSS unit.")
    parser.add_argument("--unit", type=int, required=True)
    parser.add_argument("--reviewer", default="field.engineer")
    parser.add_argument("--yes", action="store_true", help="auto-approve (non-interactive demo)")
    args = parser.parse_args()

    event = replay(args.unit)
    if event is None:
        return

    run_id = uuid.uuid4().hex[:8]
    config = {"configurable": {"thread_id": run_id}}
    graph = build_graph(checkpointer=InMemorySaver())
    print(f"\nRunning agent ({llm_name()}) ...")

    try:
        start = time.perf_counter()
        state = graph.invoke({"event": event.model_dump(), "tool_calls": []}, config)
        agent_seconds = time.perf_counter() - start  # time spent by the agent, not the human

        decision = None
        if "__interrupt__" in state:
            payload = state["__interrupt__"][0].value
            show_draft(payload)
            decision = (
                {"approved": True, "reviewer": args.reviewer, "comment": "auto-approved (--yes)"}
                if args.yes
                else ask_engineer(args.reviewer)
            )
            start = time.perf_counter()
            state = graph.invoke(Command(resume=decision), config)
            agent_seconds += time.perf_counter() - start
    except httpx.ConnectError:
        print(f"\nCannot reach the mock SAP service at {SAP_BASE_URL}.")
        print("Start it in another terminal: python -m uvicorn mock_sap.api:app --reload")
        return

    result = state.get("result")
    print(f"\nResult: {result}")
    print(f"Agent time: {agent_seconds:.1f}s  (attempts: {state.get('attempts')})")

    append_jsonl(LOG_DIR / "runs.jsonl", {
        "run_id": run_id,
        "time": datetime.now().isoformat(timespec="seconds"),
        "llm": llm_name(),
        "event": event.model_dump(),
        "query": state.get("query"),
        "tool_calls": state.get("tool_calls"),
        "draft": state.get("draft"),
        "attempts": state.get("attempts"),
        "validation_errors": state.get("validation_errors"),
        "decision": decision,
        "result": result,
        "agent_seconds": round(agent_seconds, 2),
    })
    print(f"Logged to {LOG_DIR / 'runs.jsonl'}")


if __name__ == "__main__":
    main()
