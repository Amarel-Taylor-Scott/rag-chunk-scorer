"""Chunking strategies for documents.

Each chunker turns a list of (doc_id, text) documents into a flat list of
`Chunk` objects (defined in retriever.py). A chunk carries the originating
doc_id, its index within that document, and its text.
"""

import re

from .retriever import Chunk


class Chunker:
    """Base chunker interface."""

    def chunk_documents(self, docs):
        """Chunk a list of (doc_id, text) tuples into a flat list of Chunks."""
        raise NotImplementedError


def _tokenize(text):
    """Lowercase alphanumeric tokenization (standard library only)."""
    return re.findall(r"[a-z0-9]+", text.lower())


class FixedChunker(Chunker):
    """Fixed-size token windows with optional overlap.

    Tokens are extracted with a simple alphanumeric tokenizer so chunk size is
    measured in tokens, not characters.
    """

    def __init__(self, size=64, overlap=8):
        if size <= 0:
            raise ValueError("size must be positive")
        if overlap < 0 or overlap >= size:
            raise ValueError("overlap must be in [0, size)")
        self.size = size
        self.overlap = overlap

    def chunk_documents(self, docs):
        chunks = []
        for doc_id, text in docs:
            tokens = _tokenize(text)
            if not tokens:
                continue
            step = self.size - self.overlap
            idx = 0
            start = 0
            while start < len(tokens):
                window = tokens[start:start + self.size]
                chunks.append(Chunk(doc_id, idx, " ".join(window)))
                idx += 1
                if start + self.size >= len(tokens):
                    break
                start += step
        return chunks


class ParagraphChunker(Chunker):
    """One chunk per markdown paragraph (blocks separated by blank lines)."""

    def chunk_documents(self, docs):
        chunks = []
        for doc_id, text in docs:
            paragraphs = re.split(r"\n\s*\n", text.strip())
            idx = 0
            for para in paragraphs:
                para = para.strip()
                if para:
                    chunks.append(Chunk(doc_id, idx, para))
                    idx += 1
        return chunks


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


class SentenceChunker(Chunker):
    """One chunk per sentence."""

    def chunk_documents(self, docs):
        chunks = []
        for doc_id, text in docs:
            # Normalize whitespace then split on sentence boundaries.
            flat = re.sub(r"\s+", " ", text).strip()
            if not flat:
                continue
            sentences = [s.strip() for s in _SENT_SPLIT.split(flat) if s.strip()]
            idx = 0
            for sent in sentences:
                chunks.append(Chunk(doc_id, idx, sent))
                idx += 1
        return chunks