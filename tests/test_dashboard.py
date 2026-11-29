"""Smoke test: the dashboard page renders without errors (no LLM or SAP calls until a button is clicked)."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"


def test_dashboard_renders_empty_state():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "Work order approvals"
    assert "No pending drafts" in at.info[0].value
