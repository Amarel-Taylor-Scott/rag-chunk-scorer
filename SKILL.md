---
name: rag-chunk-scorer
description: Pure-stdlib Python RAG chunking strategy simulator (Fixed, Paragraph, Sentence) and TF-IDF / Jaccard recall@k benchmark toolkit with continuous 0-100% analog confidence calibration around 70% Default Usable Confidence.
---

# rag-chunk-scorer

Use this skill when comparing chunking strategies (`FixedChunker`, `ParagraphChunker`, `SentenceChunker`) head-to-head on `recall@k` with TF-IDF cosine or Jaccard scoring without requiring any ML model or external package.

## Quickstart (Python API & CLI)

```python
from rag_chunk_scorer import (
    FixedChunker,
    ParagraphChunker,
    SentenceChunker,
    TfidfScorer,
    JaccardScorer,
    Retriever,
    make_corpus,
)

docs, queries = make_corpus()
chunks = ParagraphChunker().chunk_documents(docs)
retriever = Retriever(TfidfScorer())
```

```bash
python3 -m rag_chunk_scorer.cli
```

## Continuous 0-100% Analog Confidence Calibration (70% Default Usable Confidence)

- Express `recall@k` and normalized TF-IDF/Jaccard similarity (`round(100 * value)`) continuously on a `0-100%` (`0-100`) Analog Confidence scale.
- Use **`70%` (`70/100`)** as **Default Usable Confidence** (`default_usable_confidence_0_100 = 70`) when selecting chunking windows for a Multi-Silo Org Brain. Chunkers or passages scoring below `70%` remain retained in the analog manifold with their exact `0-100` score and explicit cross-silo epistemic contention tracking rather than being collapsed into binary pass/fail outcomes.

## Multi-Silo Analog 0-100 Org Brain Pipeline & Ecosystem

- [org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator): MIT pure-stdlib Multi-Silo Org Brain workspace generator (`v0.8.0`), `0-100` analog contention engine, RFC 8785 JCS delta sync, and STDIO/HTTP MCP server.
- [rag-chunk-ranker](https://github.com/Amarel-Taylor-Scott/rag-chunk-ranker) and [indextune](https://github.com/Amarel-Taylor-Scott/indextune): Okapi BM25 ranking and held-out retrieval index auto-tuning companions.
- [GitHub Portfolio Org Brain Playground](https://amarel-taylor-scott.github.io/playgrounds/github-portfolio-org-brain/): Interactive browser playground for `0-100` analog confidence and contention exploration.
- [GitHub Multi-Silo Org Brain Example](https://teleionlabs.com/examples/github-org-brain): Reference architecture fusing chunked DocGraph and CodeGraph silos.
- [0-100 Analog Confidence & Contention Grader](https://teleionlabs.com/grader) and [Pricing & Plans](https://teleionlabs.com/pricing): Hosted analog confidence grading (`70%` Default Usable Confidence) and managed remote MCP Org Brain tiers.

## Verification

```bash
python3 -m pytest -q
python3 -m unittest discover
```
