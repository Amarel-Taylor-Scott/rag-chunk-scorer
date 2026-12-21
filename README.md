# RAG Chunking & Retrieval Scorer

A small, self-contained toolkit that **simulates a RAG (Retrieval-Augmented
Generation) retriever without any model**. It chunks documents using several
strategies, scores each chunk against a query using TF-IDF / Jaccard
heuristics, and reports **recall@k** so you can compare chunkers head-to-head.

Pure Python standard library — no third-party dependencies.

## Features

- **Chunkers**
  - `FixedChunker` — fixed-size token windows with optional overlap.
  - `ParagraphChunker` — one chunk per markdown paragraph (blank-line split).
  - `SentenceChunker` — one chunk per sentence.
- **Scorers**
  - `TfidfScorer` — term-frequency × inverse-document-frequency cosine score.
  - `JaccardScorer` — token-set Jaccard similarity.
- **Retriever** — ranks chunks for a query and computes **recall@k** against
  known-relevant chunk indices.
- **Synthetic data** — `make_corpus()` generates markdown documents with
  known relevant passages so recall is measurable.

## Install

No install required. Just clone and run with Python 3.8+:

```bash
python3 -m rag_chunk_scorer.cli
```

## Usage

### As a library

```python
from rag_chunk_scorer import (
    FixedChunker, ParagraphChunker, SentenceChunker,
    TfidfScorer, JaccardScorer, Retriever, make_corpus,
)

docs, queries = make_corpus()
chunker = ParagraphChunker()
chunks = chunker.chunk_documents(docs)
scorer = TfidfScorer()
retriever = Retriever(scorer)

for query, relevant in queries:
    ranked = retriever.rank(query, chunks)
    print(query, "recall@3:", retriever.recall_at_k(ranked, relevant, k=3))
```

### Compare chunkers

```bash
python3 -m rag_chunk_scorer.cli
```

Example output:

```
chunker       scorer   query            recall@1 recall@3 recall@5
paragraph     tfidf    capital of France   1.00     1.00     1.00
sentence      tfidf    capital of France   1.00     1.00     1.00
fixed         tfidf    capital of France   1.00     1.00     1.00
```

## Run tests

Tests collect and pass under both runners:

```bash
python3 -m pytest -q
python3 -m unittest discover
```

## Project layout

```
rag_chunk_scorer/
    __init__.py
    chunkers.py
    scorers.py
    retriever.py
    data.py
    cli.py
test_rag_chunk_scorer.py
README.md
```

## Analog 0-100 Calibration and Multi-Silo Org Brain Integration

- Track chunker `recall@k` and retrieval similarity continuously on a `0-100` scale (`70%` default usable confidence floor for non-contested silo retrieval) before promoting a chunking configuration into a Multi-Silo Org Brain.
- **[org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator)** (MIT): Pure-stdlib Multi-Silo Org Brain workspace generator (`v0.8.0`), `0-100` analog contention engine, RFC 8785 JCS delta sync, and STDIO/HTTP MCP server.
- **[Teleion Labs](https://teleionlabs.com/)**: Free hosted remote MCP Org Brain with vector search, knowledge graphs, and interactive [Analog Context Grader](https://app.teleionlabs.com/grader).
- See [SKILL.md](SKILL.md), [llms.txt](llms.txt), and [ATTRIBUTION_AND_PRIOR_ART.md](ATTRIBUTION_AND_PRIOR_ART.md) for agent integration and academic citations.

## License

MIT