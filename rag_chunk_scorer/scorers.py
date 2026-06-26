"""Heuristic scorers that rank chunks against a query.

No models are used — only TF-IDF and Jaccard similarity computed from token
sets. Both scorers expose a `score(query, chunks)` method returning a list of
floats aligned with `chunks`.
"""

import math
import re

from .retriever import Chunk


def _tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def _token_set(text):
    return set(_tokenize(text))


class Scorer:
    """Base scorer interface."""

    def score(self, query, chunks):
        """Return a list of similarity scores, one per chunk."""
        raise NotImplementedError


class JaccardScorer(Scorer):
    """Token-set Jaccard similarity between query and each chunk."""

    def score(self, query, chunks):
        q = _token_set(query)
        scores = []
        for chunk in chunks:
            c = _token_set(chunk.text)
            if not q and not c:
                scores.append(0.0)
                continue
            union = q | c
            if not union:
                scores.append(0.0)
                continue
            scores.append(len(q & c) / len(union))
        return scores


class TfidfScorer(Scorer):
    """TF-IDF cosine similarity between the query and each chunk.

    The "corpus" for IDF is the set of chunks being scored, so IDF is computed
    on the fly per query. This keeps the scorer stateless and dependency-free.
    """

    def score(self, query, chunks):
        q_tokens = _tokenize(query)
        if not q_tokens or not chunks:
            return [0.0] * len(chunks)

        # Document frequency over chunks.
        df = {}
        for chunk in chunks:
            for term in set(_tokenize(chunk.text)):
                df[term] = df.get(term, 0) + 1
        n = len(chunks)

        idf = {term: math.log((1 + n) / (1 + freq)) + 1.0 for term, freq in df.items()}

        # Query vector (tf weighted).
        q_tf = {}
        for term in q_tokens:
            q_tf[term] = q_tf.get(term, 0) + 1
        q_vec = {term: count * idf.get(term, math.log((1 + n) / 1) + 1.0)
                 for term, count in q_tf.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        scores = []
        for chunk in chunks:
            c_tokens = _tokenize(chunk.text)
            if not c_tokens:
                scores.append(0.0)
                continue
            c_tf = {}
            for term in c_tokens:
                c_tf[term] = c_tf.get(term, 0) + 1
            c_vec = {term: count * idf.get(term, 0.0) for term, count in c_tf.items()}
            c_norm = math.sqrt(sum(v * v for v in c_vec.values())) or 1.0
            # Dot product over shared terms.
            dot = 0.0
            smaller, larger = (q_vec, c_vec) if len(q_vec) <= len(c_vec) else (c_vec, q_vec)
            for term, val in smaller.items():
                other = larger.get(term)
                if other is not None:
                    dot += val * other
            scores.append(dot / (q_norm * c_norm))
        return scores