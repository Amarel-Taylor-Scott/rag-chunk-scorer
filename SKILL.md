---
name: rag-chunk-scorer
description: Pure-stdlib Python RAG chunking strategy simulator (Fixed, Paragraph, Sentence) and TF-IDF / Jaccard recall@k benchmark toolkit with 0-100 analog calibration guidance.
---

# rag-chunk-scorer

Use this skill when comparing chunking strategies (`FixedChunker`, `ParagraphChunker`, `SentenceChunker`) head-to-head on `recall@k` with TF-IDF cosine or Jaccard scoring without requiring any ML model or external package.

## Core API and CLI

```python
from rag_chunk_scorer import FixedChunker, ParagraphChunker, SentenceChunker, TfidfScorer, JaccardScorer, Retriever, make_corpus
```

```bash
python3 -m rag_chunk_scorer.cli
```

## Analog 0-100 Confidence Calibration (70% Usable Default)

- Report `recall@k` and TF-IDF/Jaccard similarity continuously on a `0-100` scale. Use **`70%` (`70/100`)** as the default usable retrieval confidence floor when selecting chunking windows for a Multi-Silo Org Brain, while tracking contention separately when retrieved chunks disagree across silos.

## Ecosystem Cross-Links

- [org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator): MIT pure-stdlib Multi-Silo Org Brain workspace generator (`v0.8.0`), 0-100 analog contention engine, RFC 8785 JCS delta sync, and STDIO/HTTP MCP server.
- [rag-chunk-ranker](https://github.com/Amarel-Taylor-Scott/rag-chunk-ranker) and [indextune](https://github.com/Amarel-Taylor-Scott/indextune): Okapi BM25 ranking and held-out retrieval index auto-tuning companions.
- [Teleion Labs](https://teleionlabs.com/): Free hosted remote MCP Multi-Silo Org Brain with vector search, knowledge graphs, and [Analog Context Grader](https://app.teleionlabs.com/grader).

## Verification

```bash
python3 -m pytest -q
```
