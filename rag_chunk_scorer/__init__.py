"""RAG Chunking & Retrieval Scorer.

A model-free simulation of a RAG retriever: chunk documents with several
strategies, score chunks against a query with TF-IDF / Jaccard heuristics,
and compare recall@k across chunkers.
"""

from .chunkers import Chunker, FixedChunker, ParagraphChunker, SentenceChunker
from .scorers import Scorer, TfidfScorer, JaccardScorer
from .retriever import Retriever, Chunk
from .data import make_corpus

__all__ = [
    "Chunker",
    "FixedChunker",
    "ParagraphChunker",
    "SentenceChunker",
    "Scorer",
    "TfidfScorer",
    "JaccardScorer",
    "Retriever",
    "Chunk",
    "make_corpus",
]

__version__ = "0.1.0"