"""Chunk the equipment manuals, embed them, and store them in a Chroma DB.

Each "## " section of a manual becomes one chunk (one fault mode with its
symptoms, causes, actions and urgency), so a retrieved chunk is self-contained.

Run: python -m rag.ingest
"""

from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
MANUALS_DIR = ROOT / "data" / "manuals"
CHROMA_DIR = ROOT / "rag" / "chroma"
COLLECTION = "manuals"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# all-MiniLM-L6-v2 only reads the first 256 word-pieces of a text and ignores
# the rest. ~180 words is roughly 240 word-pieces, so whole chunks get embedded.
MAX_WORDS = 180

# The "Overview" section of each manual lists every monitored parameter, so it is
# similar to almost any sensor query and pushed real fault sections out of the
# top 4 (measured in Step 5). It contains no causes or actions, so we skip it.
SKIP_SECTIONS = ("Overview",)


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """Load the embedding model once (downloaded on first use, ~90 MB, runs on CPU)."""
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()  # hide a harmless "UNEXPECTED key" load report
    hf_logging.disable_progress_bar()
    return SentenceTransformer(MODEL_NAME)


def get_client(chroma_dir: Path = CHROMA_DIR) -> chromadb.ClientAPI:
    """A Chroma client that stores its data on disk in `chroma_dir`."""
    return chromadb.PersistentClient(path=str(chroma_dir), settings=Settings(anonymized_telemetry=False))


def _split_long(text: str, max_words: int) -> list[str]:
    """Pack paragraphs into pieces of at most `max_words` words."""
    pieces, current = [], []
    for para in text.split("\n\n"):
        if current and len(" ".join(current + [para]).split()) > max_words:
            pieces.append("\n\n".join(current))
            current = []
        current.append(para)
    if current:
        pieces.append("\n\n".join(current))
    return pieces


def parse_manual(path: Path, max_words: int = MAX_WORDS) -> list[dict]:
    """Split one manual into chunks: {id, text, equipment_type, section, source}."""
    text = Path(path).read_text(encoding="utf-8")
    equipment_type = next(
        line.split(":", 1)[1].strip() for line in text.splitlines() if line.startswith("equipment_type:")
    )

    chunks = []
    # Everything before the first "## " is the title and the synthetic notice.
    for block in text.split("\n## ")[1:]:
        heading, _, body = block.partition("\n")
        if heading.strip().startswith(SKIP_SECTIONS):
            continue
        for i, piece in enumerate(_split_long(body.strip(), max_words)):
            chunks.append(
                {
                    "id": f"{Path(path).stem}::{heading.strip()}::{i}",
                    # Prefixing the type and heading gives the embedding useful context.
                    "text": f"{equipment_type}: {heading.strip()}\n\n{piece}",
                    "equipment_type": equipment_type,
                    "section": heading.strip(),
                    "source": Path(path).name,
                }
            )
    return chunks


def build_index(manuals_dir: Path = MANUALS_DIR, chroma_dir: Path = CHROMA_DIR) -> int:
    """(Re)build the Chroma collection from all manuals. Returns the number of chunks."""
    chunks = [c for path in sorted(Path(manuals_dir).glob("*.md")) for c in parse_manual(path)]
    embeddings = get_model().encode([c["text"] for c in chunks], normalize_embeddings=True)

    client = get_client(chroma_dir)
    try:
        client.delete_collection(COLLECTION)  # start fresh so re-running is safe
    except Exception:
        pass  # collection did not exist yet
    collection = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=embeddings.tolist(),
        metadatas=[{k: c[k] for k in ("equipment_type", "section", "source")} for c in chunks],
    )
    return len(chunks)


def main() -> None:
    n = build_index()
    print(f"Indexed {n} chunks from {MANUALS_DIR} into {CHROMA_DIR}")


if __name__ == "__main__":
    main()
