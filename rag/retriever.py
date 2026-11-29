"""Semantic search over the indexed manuals.

Run: python -m rag.retriever "rising vibration and temperature on pump" --type "Centrifugal pump"
"""

import argparse
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel

from rag.ingest import CHROMA_DIR, COLLECTION, get_client, get_model


class Chunk(BaseModel):
    """One retrieved piece of a manual."""

    id: str
    text: str
    equipment_type: str
    section: str
    source: str
    score: float  # cosine similarity: 1 = same meaning, ~0 = unrelated


@lru_cache(maxsize=4)
def _collection(chroma_dir: Path):
    return get_client(chroma_dir).get_collection(COLLECTION)


def search(
    query: str,
    equipment_type: str | None = None,
    k: int = 4,
    chroma_dir: Path = CHROMA_DIR,
) -> list[Chunk]:
    """Return the k chunks most similar to `query`, optionally only for one equipment type.

    `equipment_type` must match the manual's type exactly, e.g. "Centrifugal pump"
    (the same value as the mock SAP equipment's "Type" field).
    """
    embedding = get_model().encode([query], normalize_embeddings=True).tolist()
    where = {"equipment_type": equipment_type} if equipment_type else None
    res = _collection(Path(chroma_dir)).query(query_embeddings=embedding, n_results=k, where=where)

    return [
        Chunk(id=id_, text=doc, score=round(1 - dist, 3), **meta)
        for id_, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the equipment manuals.")
    parser.add_argument("query")
    parser.add_argument("--type", dest="equipment_type", default=None)
    parser.add_argument("-k", type=int, default=4)
    args = parser.parse_args()
    for c in search(args.query, args.equipment_type, args.k):
        print(f"{c.score:.3f}  [{c.equipment_type}] {c.section}")


if __name__ == "__main__":
    main()
