"""Deterministic checks on the LLM's draft: priority rule table + validation.

The LLM proposes; these rules decide whether the draft is acceptable before a
human ever sees it.
"""

from agent.schemas import WorkOrderDraft

# Score bands, chosen from the trained detector's alarm scores
# (threshold ~0.58, median alarm ~0.61, 90th percentile ~0.64, max ~0.69).
SEVERE_SCORE = 0.63
MODERATE_SCORE = 0.60

# Rows: score band. Columns: SAP equipment criticality (A = most critical).
# Criticality A is one level more urgent, as the manuals' urgency guidance says.
PRIORITY_TABLE: dict[str, dict[str, str]] = {
    "severe": {"A": "1-Emergency", "B": "2-High", "C": "3-Medium"},
    "moderate": {"A": "2-High", "B": "3-Medium", "C": "4-Low"},
    "mild": {"A": "3-Medium", "B": "4-Low", "C": "4-Low"},
}

RULE_TABLE_TEXT = f"""| anomaly score | criticality A | criticality B | criticality C |
|---|---|---|---|
| severe (>= {SEVERE_SCORE}) | 1-Emergency | 2-High | 3-Medium |
| moderate ({MODERATE_SCORE} to {SEVERE_SCORE}) | 2-High | 3-Medium | 4-Low |
| mild (< {MODERATE_SCORE}) | 3-Medium | 4-Low | 4-Low |"""


def score_band(score: float) -> str:
    if score >= SEVERE_SCORE:
        return "severe"
    if score >= MODERATE_SCORE:
        return "moderate"
    return "mild"


def expected_priority(criticality: str, score: float) -> str:
    """Priority the rule table requires for this equipment and anomaly score."""
    return PRIORITY_TABLE[score_band(score)][criticality]


def validate_draft(
    draft: WorkOrderDraft, event: dict, equipment: dict | None, evidence_labels: list[str]
) -> list[str]:
    """Return a list of human-readable problems; empty means the draft is valid."""
    errors = []
    if equipment is None:
        return [f"Equipment {event['equipment_id']} does not exist in SAP"]
    if draft.equipment_id != event["equipment_id"]:
        errors.append(f"equipment_id must be {event['equipment_id']}, got {draft.equipment_id}")

    expected = expected_priority(equipment["Criticality"], event["anomaly_score"])
    if draft.priority != expected:
        errors.append(
            f"priority must be {expected} (criticality {equipment['Criticality']}, "
            f"score {event['anomaly_score']} is {score_band(event['anomaly_score'])}), got {draft.priority}"
        )
    if len(draft.probable_cause.strip()) < 10:
        errors.append("probable_cause is empty or too short")
    if len(draft.recommended_action.strip()) < 10:
        errors.append("recommended_action is empty or too short")
    if not draft.evidence_refs:
        errors.append("evidence_refs is empty: cite at least one evidence label")
    unknown = [r for r in draft.evidence_refs if r not in evidence_labels]
    if unknown:
        errors.append(f"evidence_refs {unknown} are not valid labels (valid: {evidence_labels})")
    return errors
