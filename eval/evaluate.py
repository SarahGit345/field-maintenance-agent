"""Run the agent on the scenarios in data/eval/scenarios.json and report metrics.

Approval is skipped and nothing is submitted. The mock SAP API runs in-process
(FastAPI TestClient), so no server is needed; the LLM and RAG are real.

Each fault scenario names the manual section that describes its fault, so a
wrong cause can be traced to either retrieval (the right section was never
retrieved) or the LLM (it was retrieved but not chosen). "Weak evidence"
scenarios have a sensor pattern that matches no fault in the manual; the agent
should then not claim high confidence.

Run: python -m eval.evaluate [--tag baseline] [--limit 5]
"""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

from fastapi.testclient import TestClient

from agent import tools
from agent.config import get_llm, llm_name
from agent.graph import build_graph
from agent.schemas import AnomalyEvent
from mock_sap.api import app

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ROOT / "data" / "eval" / "scenarios.json"
RESULTS_DIR = ROOT / "eval" / "results"


def score_row(scenario: dict, state: dict, latency: float) -> dict:
    """Compare the agent's final state with what the scenario expects."""
    draft = state.get("draft") or {}
    cause = draft.get("probable_cause", "").lower()
    valid = not state.get("validation_errors")
    evidence = state.get("evidence", [])
    retrieved = [c["section"] for c in evidence]
    cited = [c["section"] for c in evidence if c["label"] in draft.get("evidence_refs", [])]
    expected = scenario.get("expected_section")
    is_fault = expected is not None
    return {
        "id": scenario["id"],
        "equipment_id": scenario["equipment_id"],
        "intended_fault": scenario["intended_fault"],
        "expected_priority": scenario["expected_priority"],
        "priority": draft.get("priority"),
        "priority_ok": draft.get("priority") == scenario["expected_priority"],
        # Fault scenarios only (None for weak-evidence scenarios):
        "keyword_ok": any(k in cause for k in scenario["cause_keywords"]) if is_fault else None,
        "retrieval_hit": expected in retrieved if is_fault else None,
        "retrieval_top1": (bool(retrieved) and retrieved[0] == expected) if is_fault else None,
        "section_cited": expected in cited if is_fault else None,
        # Weak-evidence scenarios only:
        "weak_flagged": draft.get("confidence") in ("low", "medium") if not is_fault else None,
        "valid_first_try": valid and state.get("attempts") == 1,
        "valid_final": valid,
        "attempts": state.get("attempts"),
        "confidence": draft.get("confidence"),
        "retrieved_sections": retrieved,
        "cited_sections": cited,
        "probable_cause": draft.get("probable_cause"),
        "errors": state.get("validation_errors"),
        "first_try_errors": (state.get("validation_history") or [None])[0],
        "latency_s": round(latency, 2),
    }


def run_scenario(graph, scenario: dict) -> dict:
    """Run one scenario through the graph and score it."""
    event = AnomalyEvent(
        equipment_id=scenario["equipment_id"], unit=0, cycle=0,
        anomaly_score=scenario["anomaly_score"], top_sensors=scenario["top_sensors"],
    )
    start = time.perf_counter()
    state = graph.invoke({"event": event.model_dump(), "tool_calls": []})
    return score_row(scenario, state, time.perf_counter() - start)


def failed_row(scenario: dict, exc: Exception) -> dict:
    """A scenario that crashed (e.g. LLM timeout) counts as wrong on every metric."""
    is_fault = scenario.get("expected_section") is not None
    return {"id": scenario["id"], "equipment_id": scenario["equipment_id"],
            "intended_fault": scenario["intended_fault"], "expected_priority": scenario["expected_priority"],
            "priority": None, "priority_ok": False,
            "keyword_ok": False if is_fault else None, "retrieval_hit": None, "retrieval_top1": None,
            "section_cited": False if is_fault else None, "weak_flagged": None if is_fault else False,
            "valid_first_try": False, "valid_final": False,
            "errors": [f"{type(exc).__name__}: {str(exc)[:300]}"], "latency_s": float("nan")}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a proportion k/n (Wilson score interval).

    With small n a measured 75% could really be anything from about 50% to 90%;
    reporting the interval keeps comparisons between runs honest.
    """
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def rate(rows: list[dict], key) -> dict:
    """Share of rows where key is true, skipping rows where it does not apply (None)."""
    values = [key(r) if callable(key) else r.get(key) for r in rows]
    values = [v for v in values if v is not None]
    k, n = sum(bool(v) for v in values), len(values)
    lo, hi = wilson(k, n)
    return {"value": k / n if n else math.nan, "k": k, "n": n, "ci95": [round(lo, 3), round(hi, 3)]}


def first_try_priority_ok(row: dict) -> bool:
    """Was the LLM's own first priority right, before the validator's retry?"""
    errors = row.get("first_try_errors")
    return errors is not None and not any("priority" in e for e in errors)


def summarise(rows: list[dict]) -> dict:
    latencies = sorted(r["latency_s"] for r in rows if r["latency_s"] == r["latency_s"])  # skip NaN (crashed runs)
    p95_index = min(len(latencies) - 1, round(0.95 * (len(latencies) - 1)))  # nearest rank
    return {
        "n": len(rows),
        "priority_accuracy": rate(rows, "priority_ok"),
        "priority_accuracy_first_try": rate(rows, first_try_priority_ok),
        "retrieval_hit_at_4": rate(rows, "retrieval_hit"),
        "retrieval_top1": rate(rows, "retrieval_top1"),
        "correct_section_cited": rate(rows, "section_cited"),
        "cause_keyword_match": rate(rows, "keyword_ok"),
        "weak_evidence_flagged": rate(rows, "weak_flagged"),
        "valid_first_try": rate(rows, "valid_first_try"),
        "valid_after_retry": rate(rows, "valid_final"),
        "median_latency_s": statistics.median(latencies) if latencies else math.nan,
        "p95_latency_s": latencies[p95_index] if latencies else math.nan,
    }


METRIC_LABELS = {
    "priority_accuracy": "Priority accuracy (final, after validation)",
    "priority_accuracy_first_try": "Priority accuracy (LLM first try)",
    "retrieval_hit_at_4": "Correct manual section retrieved (top 4)",
    "retrieval_top1": "Correct manual section ranked first",
    "correct_section_cited": "Correct manual section cited by the LLM",
    "cause_keyword_match": "Probable cause contains the fault keyword",
    "weak_evidence_flagged": "Weak evidence flagged (confidence not high)",
    "valid_first_try": "Validation pass, first try",
    "valid_after_retry": "Validation pass, after one retry",
}


def format_table(summary: dict) -> str:
    lines = ["| Metric | Value | 95% interval |", "|---|---|---|"]
    for key, label in METRIC_LABELS.items():
        m = summary[key]
        lines.append(f"| {label} | {m['value']:.0%} ({m['k']}/{m['n']}) | {m['ci95'][0]:.0%} to {m['ci95'][1]:.0%} |")
    lines.append(f"| Median / p95 latency per run | {summary['median_latency_s']:.1f} s / "
                 f"{summary['p95_latency_s']:.1f} s | |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the agent on fixed scenarios.")
    parser.add_argument("--tag", default="latest", help="name for the results file")
    parser.add_argument("--limit", type=int, default=None, help="only run the first N scenarios")
    args = parser.parse_args()

    scenarios = json.loads(SCENARIOS.read_text())[: args.limit]
    client = TestClient(app)
    tools.get_client = lambda: client  # in-process mock SAP, no server needed

    llm = get_llm()
    print(f"Warming up {llm_name()} and the embedding model ...", flush=True)
    llm.invoke("Reply with OK.")  # so model loading time is not counted in run latency
    tools.search_manuals("warm up", None, 1)

    graph = build_graph(llm=llm, require_approval=False)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{args.tag}.json"
    rows = []
    for s in scenarios:
        try:
            row = run_scenario(graph, s)
        except Exception as exc:  # e.g. LLM timeout: count as a failed scenario, keep going
            row = failed_row(s, exc)
        rows.append(row)
        flags = " ".join(f"{k}={'-' if row[k] is None else 'Y' if row[k] else 'n'}"
                         for k in ("priority_ok", "retrieval_hit", "section_cited", "weak_flagged"))
        print(f"{row['id']} {row['equipment_id']:<9} {row['intended_fault']:<18} "
              f"{row['priority']!s:<12} {flags}  {row['latency_s']:.1f}s", flush=True)
        # Save after every scenario so a crash or shutdown keeps the finished rows.
        out.write_text(json.dumps({"llm": llm_name(), "partial": True, "rows": rows}, indent=2))

    summary = summarise(rows)
    out.write_text(json.dumps({"llm": llm_name(), "summary": summary, "rows": rows}, indent=2))

    print(f"\nResults ({llm_name()}, {summary['n']} scenarios)")
    print(format_table(summary))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
