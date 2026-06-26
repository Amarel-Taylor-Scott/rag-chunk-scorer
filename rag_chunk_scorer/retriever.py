"""Retriever: ranks chunks for a query and evaluates recall@k."""

from dataclasses import dataclass


@dataclass
class Chunk:
    """A single chunk of a document."""
    doc_id: str
    index: int        # position within the source document
    text: str


@dataclass
class RankedItem:
    """A chunk paired with its score and global rank position."""
    rank: int
    score: float
    chunk: Chunk


class Retriever:
    """Ranks chunks against a query using a Scorer.

    Relevant chunks are identified by their global index in the flat chunk
    list (the position returned by `chunk_documents`). Use the module-level
    `recall_at_k` helper to evaluate retrieval against known-relevant indices.
    """

    def __init__(self, scorer):
        self.scorer = scorer

    def rank(self, query, chunks):
        """Return RankedItems sorted by descending score (stable on ties)."""
        scores = self.scorer.score(query, chunks)
        # Stable sort by descending score; ties keep original order.
        order = sorted(range(len(chunks)), key=lambda i: -scores[i])
        return [
            RankedItem(rank=rank, score=scores[i], chunk=chunks[i])
            for rank, i in enumerate(order)
        ]


def recall_at_k(ranked, relevant, k, chunks):
    """Fraction of relevant chunk indices found in the top-k ranked items.

    - ranked: list[RankedItem] from Retriever.rank
    - relevant: iterable of global chunk indices (positions in `chunks`)
    - k: cutoff
    - chunks: the original flat chunk list passed to rank()

    Returns 0.0 when there are no relevant items or k <= 0.
    """
    relevant = set(relevant)
    if not relevant or k <= 0:
        return 0.0
    # Map each chunk identity back to its global index in the flat list.
    index_by_id = {}
    for i, chunk in enumerate(chunks):
        index_by_id[(chunk.doc_id, chunk.index)] = i
    found = set()
    for item in ranked[:k]:
        gi = index_by_id.get((item.chunk.doc_id, item.chunk.index))
        if gi is not None and gi in relevant:
            found.add(gi)
    return len(found) / len(relevant)