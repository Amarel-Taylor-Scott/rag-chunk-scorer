# RAG Chunking & Retrieval Scorer

A small, self-contained toolkit that **simulates a RAG (Retrieval-Augmented
Generation) retriever without any model**. It chunks documents using several
strategies, scores each chunk against a query using TF-IDF / Jaccard
heuristics, and reports **recall@k** so you can compare chunkers head-to-head.

Pure Python standard library - no third-party dependencies.

## Features

- **Chunkers**
  - `FixedChunker` - fixed-size token windows with optional overlap.
  - `ParagraphChunker` - one chunk per markdown paragraph (blank-line split).
  - `SentenceChunker` - one chunk per sentence.
- **Scorers**
  - `TfidfScorer` - term-frequency x inverse-document-frequency cosine score.
  - `JaccardScorer` - token-set Jaccard similarity.
- **Retriever** - ranks chunks for a query and computes **recall@k** against
  known-relevant chunk indices.
- **Synthetic data** - `make_corpus()` generates markdown documents with
  known relevant passages so recall is measurable.

## Install

No install required. Just clone and run with Python 3.9+:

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

## Multi-Silo Analog 0-100 Org Brain Pipeline & Ecosystem

- **Continuous `0-100%` Analog Confidence Calibration (`70%` Default Usable Confidence)**: Map chunker `recall@k` (`[0.0, 1.0] -> 0-100%`) and TF-IDF/Jaccard similarity onto a continuous `0-100` Analog Confidence and Signal Strength scale centered on **`70%` (`70/100`) Default Usable Confidence** when selecting chunking windows for a Multi-Silo Org Brain. Configurations and retrieved passages below `70%` remain retained in the analog manifold with their exact `0-100` score and cross-silo contention telemetry rather than being filtered by binary pass/fail gates.
- **[org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator)** (MIT): Pure-stdlib Multi-Silo Org Brain workspace generator (`v0.8.0`) with continuous `0-100` Analog Confidence, Signal Strength, and Epistemic Contention calibration, bidirectional Markdown/Obsidian sync, and zero-dependency STDIO + Streamable HTTP `/mcp/v1` MCP server.
- **[GitHub Portfolio Org Brain Playground](https://amarel-taylor-scott.github.io/playgrounds/github-portfolio-org-brain/)**: Interactive browser playground exploring multi-silo `0-100` analog confidence and contention across open-source repositories.
- **[GitHub Multi-Silo Org Brain Example](https://teleionlabs.com/examples/github-org-brain)**: Reference walkthrough of CodeGraph, DocGraph, and chunked RAG signals fused into an analog `0-100` Org Brain.
- **[0-100 Analog Confidence & Contention Grader](https://teleionlabs.com/grader)**: Live grader scoring context, chunking coverage, and cross-silo epistemic contention on a continuous `0-100%` scale (`70%` Default Usable Confidence).
- **[Teleion Labs Hosted Multi-Silo Org Brain Pricing & Plans](https://teleionlabs.com/pricing)**: Managed remote MCP Org Brain tiers with vector search, hybrid knowledge graphs, and team workspaces.
- See [SKILL.md](SKILL.md), [llms.txt](llms.txt), and [ATTRIBUTION_AND_PRIOR_ART.md](ATTRIBUTION_AND_PRIOR_ART.md) for agent integration and academic citations.

## License

MIT - see [LICENSE](LICENSE).
