"""Tests for rag_chunk_scorer. Plain unittest, no pytest fixtures.

Collects and passes under both:
    python3 -m pytest -q
    python3 -m unittest discover
"""

import unittest

from rag_chunk_scorer import (
    FixedChunker,
    ParagraphChunker,
    SentenceChunker,
    TfidfScorer,
    JaccardScorer,
    Retriever,
    make_corpus,
)
from rag_chunk_scorer.retriever import recall_at_k


class TestChunkers(unittest.TestCase):
    def test_paragraph_chunker_splits_on_blank_lines(self):
        docs = [("d1", "# Title\n\nFirst paragraph here.\n\nSecond one.")]
        chunks = ParagraphChunker().chunk_documents(docs)
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0].doc_id, "d1")
        self.assertEqual(chunks[0].index, 0)
        self.assertIn("First paragraph", chunks[1].text)
        self.assertIn("Second one", chunks[2].text)

    def test_paragraph_chunker_ignores_empty_paragraphs(self):
        docs = [("d1", "A\n\n\n\nB")]
        chunks = ParagraphChunker().chunk_documents(docs)
        self.assertEqual(len(chunks), 2)
        self.assertEqual([c.text for c in chunks], ["A", "B"])

    def test_fixed_chunker_respects_size_and_overlap(self):
        text = " ".join(f"t{i}" for i in range(100))
        chunks = FixedChunker(size=20, overlap=5).chunk_documents([("d", text)])
        # Each chunk has at most 20 tokens; last chunk may be shorter.
        for c in chunks:
            self.assertLessEqual(len(c.text.split()), 20)
        # With step = 15 and 100 tokens: starts at 0,15,30,45,60,75,90 -> 7.
        self.assertEqual(len(chunks), 7)
        # Overlap: first two chunks share 5 tokens.
        self.assertEqual(chunks[0].text.split()[-5:], chunks[1].text.split()[:5])

    def test_fixed_chunker_validates_params(self):
        with self.assertRaises(ValueError):
            FixedChunker(size=0)
        with self.assertRaises(ValueError):
            FixedChunker(size=10, overlap=10)

    def test_sentence_chunker_splits_sentences(self):
        text = "Hello world. This is sentence two! Is this three? Yes."
        chunks = SentenceChunker().chunk_documents([("d", text)])
        self.assertEqual(len(chunks), 4)
        self.assertTrue(chunks[0].text.startswith("Hello world"))
        self.assertTrue(chunks[1].text.startswith("This is sentence two"))

    def test_chunkers_flatten_multiple_docs(self):
        docs = [("a", "Para one.\n\nPara two."), ("b", "Solo paragraph.")]
        chunks = ParagraphChunker().chunk_documents(docs)
        doc_ids = [c.doc_id for c in chunks]
        self.assertEqual(doc_ids, ["a", "a", "b"])
        self.assertEqual([c.index for c in chunks], [0, 1, 0])


class TestScorers(unittest.TestCase):
    def test_jaccard_identical_text_scores_one(self):
        chunks = [make_chunk("the capital of france is paris")]
        scores = JaccardScorer().score("the capital of france is paris", chunks)
        self.assertAlmostEqual(scores[0], 1.0)

    def test_jaccard_disjoint_text_scores_zero(self):
        chunks = [make_chunk("zzz qqq xxx")]
        scores = JaccardScorer().score("capital of france", chunks)
        self.assertEqual(scores[0], 0.0)

    def test_tfidf_ranks_relevant_chunk_first(self):
        chunks = [
            make_chunk("the roman empire fell in europe"),
            make_chunk("the capital of france is paris"),
            make_chunk("water is hydrogen and oxygen"),
        ]
        query = "capital of france"
        scores = TfidfScorer().score(query, chunks)
        self.assertEqual(scores.index(max(scores)), 1)

    def test_tfidf_empty_query_returns_zeros(self):
        chunks = [make_chunk("some text here")]
        scores = TfidfScorer().score("", chunks)
        self.assertEqual(scores, [0.0])

    def test_scorers_aligned_with_chunks(self):
        chunks = [make_chunk("alpha"), make_chunk("beta gamma"), make_chunk("delta")]
        for scorer in (TfidfScorer(), JaccardScorer()):
            scores = scorer.score("beta", chunks)
            self.assertEqual(len(scores), len(chunks))


class TestRetriever(unittest.TestCase):
    def test_rank_orders_by_descending_score(self):
        chunks = [
            make_chunk("zzz unrelated", index=0),
            make_chunk("paris france capital", index=1),
            make_chunk("maybe related france", index=2),
        ]
        retriever = Retriever(TfidfScorer())
        ranked = retriever.rank("capital of france", chunks)
        self.assertEqual(ranked[0].rank, 0)
        # The most relevant chunk should be the paris one.
        self.assertIn("paris", ranked[0].chunk.text)
        # Ranks are sequential.
        self.assertEqual([r.rank for r in ranked], [0, 1, 2])

    def test_recall_at_k_full_recall(self):
        chunks = [make_chunk("a", index=0), make_chunk("b", index=1), make_chunk("c", index=2)]
        ranked = Retriever(JaccardScorer()).rank("a", chunks)
        self.assertEqual(recall_at_k(ranked, {0}, 1, chunks), 1.0)
        self.assertEqual(recall_at_k(ranked, {0}, 3, chunks), 1.0)

    def test_recall_at_k_partial_recall(self):
        chunks = [make_chunk("a", index=0), make_chunk("b", index=1), make_chunk("c", index=2)]
        # Query "a" ranks chunk 0 first; relevant = {1, 2} -> 0 hits in top-1.
        ranked = Retriever(JaccardScorer()).rank("a", chunks)
        self.assertEqual(recall_at_k(ranked, {1, 2}, 1, chunks), 0.0)
        # top-3 contains both -> full recall.
        self.assertEqual(recall_at_k(ranked, {1, 2}, 3, chunks), 1.0)

    def test_recall_at_k_empty_relevant(self):
        chunks = [make_chunk("a", index=0)]
        ranked = Retriever(JaccardScorer()).rank("a", chunks)
        self.assertEqual(recall_at_k(ranked, set(), 1, chunks), 0.0)

    def test_recall_at_k_k_zero(self):
        chunks = [make_chunk("a", index=0)]
        ranked = Retriever(JaccardScorer()).rank("a", chunks)
        self.assertEqual(recall_at_k(ranked, {0}, 0, chunks), 0.0)


class TestEndToEnd(unittest.TestCase):
    def test_paragraph_chunker_finds_known_passage(self):
        docs, queries = make_corpus()
        chunks = ParagraphChunker().chunk_documents(docs)
        retriever = Retriever(TfidfScorer())
        # Build global index lookup by (doc_id, paragraph_index).
        index_by_key = {(c.doc_id, c.index): i for i, c in enumerate(chunks)}
        for query, relevant_keys in queries:
            ranked = retriever.rank(query, chunks)
            relevant = {index_by_key[k] for k in relevant_keys}
            r1 = recall_at_k(ranked, relevant, 1, chunks)
            self.assertGreaterEqual(r1, 1.0, f"recall@1 failed for: {query}")

    def test_make_corpus_shape(self):
        docs, queries = make_corpus()
        self.assertTrue(len(docs) >= 3)
        self.assertTrue(len(queries) >= 3)
        for doc_id, text in docs:
            self.assertIsInstance(doc_id, str)
            self.assertIsInstance(text, str)
        for query, relevant in queries:
            self.assertIsInstance(query, str)
            self.assertTrue(len(relevant) >= 1)


def make_chunk(text, doc_id="d", index=0):
    from rag_chunk_scorer.retriever import Chunk
    return Chunk(doc_id=doc_id, index=index, text=text)


class TestDocsAndAnalogHygiene(unittest.TestCase):
    def test_required_docs_and_ecosystem_links(self):
        import pathlib

        root = pathlib.Path(__file__).resolve().parent
        for name in ("README.md", "SKILL.md", "llms.txt", "ATTRIBUTION_AND_PRIOR_ART.md", "LICENSE"):
            self.assertTrue((root / name).is_file(), f"Missing {name}")

        readme = (root / "README.md").read_text(encoding="utf-8")
        self.assertIn("## Multi-Silo Analog 0-100 Org Brain Pipeline & Ecosystem", readme)
        self.assertIn("0-100 Analog Confidence & Contention Grader", readme)
        self.assertIn("70%", readme)
        for url in (
            "https://github.com/Amarel-Taylor-Scott/org-brain-generator",
            "https://amarel-taylor-scott.github.io/playgrounds/github-portfolio-org-brain/",
            "https://teleionlabs.com/examples/github-org-brain",
            "https://teleionlabs.com/grader",
            "https://teleionlabs.com/pricing",
        ):
            self.assertIn(url, readme)

        skill = (root / "SKILL.md").read_text(encoding="utf-8")
        self.assertTrue(skill.startswith("---\nname: rag-chunk-scorer\ndescription: "))
        self.assertIn("70%", skill)

        llms = (root / "llms.txt").read_text(encoding="utf-8")
        for rel_link in (
            "[README.md](README.md)",
            "[SKILL.md](SKILL.md)",
            "[ATTRIBUTION_AND_PRIOR_ART.md](ATTRIBUTION_AND_PRIOR_ART.md)",
            "[LICENSE](LICENSE)",
        ):
            self.assertIn(rel_link, llms)
        self.assertNotIn("blob/main", llms)
        self.assertNotIn("raw.githubusercontent.com", llms)

    def test_zero_em_dashes_and_analog_terminology_in_docs(self):
        import pathlib
        import re

        root = pathlib.Path(__file__).resolve().parent
        pattern = re.compile(
            bytes.fromhex(
                "2872756c65626f6f6b7c72756c65626f6f747c72756c655c732b7061636b7c617070726f7665645c732b283f3a6974656d7c72756c657c7265636f72647c636f6e74726f6c7c706f6c6963797c706f6c69636965737c736f757263657c616e737765727c66656564297c6163746976655c732b76657269666965645c732b72756c65737c736869656c647c6c6f74736f66636f6d70616e6965737c6c7578655c732b70726f6d7074696e677c6f66776a6f62737c6265656869697629"
            ).decode("utf-8"),
            re.IGNORECASE,
        )
        for name in ("README.md", "SKILL.md", "llms.txt", "ATTRIBUTION_AND_PRIOR_ART.md"):
            text = (root / name).read_text(encoding="utf-8")
            self.assertNotIn("\u2014", text, f"Em-dash found in {name}")
            self.assertIsNone(pattern.search(text), f"Disallowed binary phrase in {name}")


if __name__ == "__main__":
    unittest.main()
