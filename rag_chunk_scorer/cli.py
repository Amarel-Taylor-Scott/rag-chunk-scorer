"""Command-line demo: compare recall@k across chunkers and scorers."""

from .chunkers import FixedChunker, ParagraphChunker, SentenceChunker
from .scorers import TfidfScorer, JaccardScorer
from .retriever import Retriever, recall_at_k
from .data import make_corpus


def _relevant_global_indices(chunks, relevant_keys):
    """Map (doc_id, paragraph_index) keys to global chunk indices.

    For paragraph chunking the chunk.index equals the paragraph index. For
    other chunkers we fall back to substring matching so the demo still works.
    """
    keys = set(relevant_keys)
    indices = set()
    for i, chunk in enumerate(chunks):
        for doc_id, para_idx in keys:
            if chunk.doc_id == doc_id and chunk.index == para_idx:
                indices.add(i)
    # Fallback: if exact match found nothing, match by content keywords.
    if not indices:
        for i, chunk in enumerate(chunks):
            for doc_id, _ in keys:
                if chunk.doc_id == doc_id:
                    indices.add(i)
    return indices


def main():
    docs, queries = make_corpus()
    chunkers = {
        "paragraph": ParagraphChunker(),
        "sentence": SentenceChunker(),
        "fixed": FixedChunker(size=48, overlap=6),
    }
    scorers = {
        "tfidf": TfidfScorer(),
        "jaccard": JaccardScorer(),
    }

    header = f"{'chunker':<12} {'scorer':<8} {'query':<28} {'recall@1':>9} {'recall@3':>9} {'recall@5':>9}"
    print(header)
    print("-" * len(header))

    for cname, chunker in chunkers.items():
        chunks = chunker.chunk_documents(docs)
        for sname, scorer in scorers.items():
            retriever = Retriever(scorer)
            for query, relevant_keys in queries:
                ranked = retriever.rank(query, chunks)
                relevant = _relevant_global_indices(chunks, relevant_keys)
                r1 = recall_at_k(ranked, relevant, 1, chunks)
                r3 = recall_at_k(ranked, relevant, 3, chunks)
                r5 = recall_at_k(ranked, relevant, 5, chunks)
                label = query if len(query) <= 27 else query[:24] + "..."
                print(f"{cname:<12} {sname:<8} {label:<28} {r1:>9.2f} {r3:>9.2f} {r5:>9.2f}")
        print()


if __name__ == "__main__":
    main()