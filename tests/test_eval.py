"""Tests for the evaluation scoring (no LLM needed)."""

import json
from pathlib import Path

import pytest

from agent.rules import expected_priority
from eval.evaluate import score_row, summarise, wilson

SCENARIOS = json.loads((Path(__file__).resolve().parents[1] / "data" / "eval" / "scenarios.json").read_text())
CRITICALITY = {"PUMP-101": "A", "COMP-201": "A", "SEP-301": "B"}  # mock SAP seed data


def test_scenarios_are_consistent():
    """Expected priorities follow the rule table, and IDs are unique."""
    assert len({s["id"] for s in SCENARIOS}) == len(SCENARIOS)
    for s in SCENARIOS:
        assert s["expected_priority"] == expected_priority(CRITICALITY[s["equipment_id"]], s["anomaly_score"])
        assert (s["expected_section"] is None) == (s["intended_fault"] == "weak evidence")


def _state(sections: list[str], refs: list[str], cause: str, confidence: str = "medium") -> dict:
    evidence = [{"label": f"E{i}", "section": sec} for i, sec in enumerate(sections, start=1)]
    draft = {"priority": "2-High", "probable_cause": cause, "evidence_refs": refs, "confidence": confidence}
    return {"evidence": evidence, "draft": draft, "validation_errors": [], "attempts": 1,
            "validation_history": [[]]}


def test_score_row_separates_retrieval_from_llm_errors():
    scenario = {"id": "X", "equipment_id": "PUMP-101", "intended_fault": "cavitation",
                "expected_priority": "2-High", "expected_section": "Cavitation", "cause_keywords": ["cavitation"]}
    # Retrieved (2nd place) but the LLM cited another section: an LLM error, not a retrieval error.
    row = score_row(scenario, _state(["Impeller wear or blockage", "Cavitation"], ["E1"], "Impeller wear: ..."), 1.0)
    assert row["retrieval_hit"] and not row["retrieval_top1"]
    assert not row["section_cited"] and not row["keyword_ok"]
    assert row["priority_ok"] and row["valid_first_try"] and row["weak_flagged"] is None


def test_weak_evidence_scenario_checks_confidence_only():
    scenario = {"id": "W", "equipment_id": "SEP-301", "intended_fault": "weak evidence",
                "expected_priority": "2-High", "expected_section": None, "cause_keywords": []}
    high = score_row(scenario, _state(["Foaming"], ["E1"], "Foaming: ...", "high"), 1.0)
    low = score_row(scenario, _state(["Foaming"], ["E1"], "Weak evidence: ...", "low"), 1.0)
    assert high["weak_flagged"] is False and low["weak_flagged"] is True
    assert high["keyword_ok"] is None and high["section_cited"] is None


def test_wilson_interval():
    lo, hi = wilson(15, 20)  # 75% of 20
    assert lo == pytest.approx(0.531, abs=0.01) and hi == pytest.approx(0.888, abs=0.01)
    assert wilson(20, 20)[1] == pytest.approx(1.0)


def test_summarise_skips_metrics_that_do_not_apply():
    rows = [
        {"priority_ok": True, "keyword_ok": True, "retrieval_hit": True, "retrieval_top1": True,
         "section_cited": True, "weak_flagged": None, "valid_first_try": True, "valid_final": True,
         "first_try_errors": [], "latency_s": 10.0},
        {"priority_ok": True, "keyword_ok": None, "retrieval_hit": None, "retrieval_top1": None,
         "section_cited": None, "weak_flagged": False, "valid_first_try": True, "valid_final": True,
         "first_try_errors": ["priority must be 2-High"], "latency_s": 20.0},
    ]
    s = summarise(rows)
    assert s["correct_section_cited"]["n"] == 1 and s["weak_evidence_flagged"]["n"] == 1
    assert s["priority_accuracy_first_try"]["value"] == 0.5
    assert s["median_latency_s"] == 15.0
