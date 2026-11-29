"""RAG tests: chunking (fast, no model) and retrieval quality (builds a temporary index)."""

import pytest

from rag.ingest import MANUALS_DIR, MAX_WORDS, build_index, parse_manual
from rag.retriever import search

EQUIPMENT_TYPES = {"Centrifugal pump", "Reciprocating compressor", "Separator"}


def test_manuals_are_marked_synthetic():
    for path in MANUALS_DIR.glob("*.md"):
        assert "SYNTHETIC DOCUMENT" in path.read_text(encoding="utf-8")[:500]


def test_parse_manual_chunks_have_metadata_and_fit_model():
    chunks = [c for p in sorted(MANUALS_DIR.glob("*.md")) for c in parse_manual(p)]
    assert {c["equipment_type"] for c in chunks} == EQUIPMENT_TYPES
    assert len({c["id"] for c in chunks}) == len(chunks)  # ids are unique
    for c in chunks:
        assert c["section"] and "SYNTHETIC" not in c["text"]  # preamble is skipped
        # +10 words allowance for the "<type>: <heading>" prefix
        assert len(c["text"].split()) <= MAX_WORDS + 10


def test_long_section_is_split(tmp_path):
    manual = tmp_path / "x.md"
    para = " ".join(["word"] * 60)
    manual.write_text(f"# T\nequipment_type: Pump\n\n## Long\n{para}\n\n{para}\n\n{para}\n")
    chunks = parse_manual(manual, max_words=100)
    assert len(chunks) == 3
    assert all(c["section"] == "Long" for c in chunks)


@pytest.fixture(scope="module")
def chroma_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("chroma")
    build_index(MANUALS_DIR, path)
    return path


def test_pump_vibration_query_finds_bearing_or_misalignment(chroma_dir):
    """Acceptance test from the spec (no equipment filter, so it is the harder case)."""
    top3 = search("rising vibration and temperature on pump", k=3, chroma_dir=chroma_dir)
    assert all(c.equipment_type == "Centrifugal pump" for c in top3)
    sections = " ".join(c.section.lower() for c in top3)
    assert "bearing" in sections or "misalignment" in sections


def test_equipment_filter(chroma_dir):
    results = search("liquid carryover and level alarms", "Separator", k=4, chroma_dir=chroma_dir)
    assert len(results) == 4
    assert all(c.equipment_type == "Separator" for c in results)
    assert results == sorted(results, key=lambda c: c.score, reverse=True)
