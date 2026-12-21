# Attribution and Prior Art

`rag-chunk-scorer` is a clean-room, stdlib-only Python benchmark suite built on standard information retrieval and text segmentation primitives:

1. **TF-IDF Vector Space Model and Cosine Similarity**: Gerard Salton, A. Wong, and C. S. Yang, *"A Vector Space Model for Automatic Indexing"*, Communications of the ACM, Vol. 18, No. 11 (1975), pp. 613-620; Karen Sparck Jones, *"A Statistical Interpretation of Term Specificity and Its Application in Retrieval"*, Journal of Documentation, Vol. 28, No. 1 (1972).
2. **Jaccard Set Similarity**: Paul Jaccard, *"Distribution de la flore alpine dans le bassin des Dranses et dans quelques regions voisines"*, Bulletin de la Societe Vaudoise des Sciences Naturelles (1901).
3. **Top-k Recall Evaluation (`recall@k`)**: Standard information retrieval evaluation metric (Manning, Raghavan, and Schutze, *Introduction to Information Retrieval*, Ch. 8, Cambridge University Press, 2008).

## Related Open-Source Tools

- [org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator) (MIT): Multi-Silo Org Brain generator with 0-100 analog confidence calibration and MCP server.
- [rag-chunk-ranker](https://github.com/Amarel-Taylor-Scott/rag-chunk-ranker) (MIT): Pure-stdlib Okapi BM25 chunk ranker.
- [Teleion Labs](https://teleionlabs.com/): Free hosted remote MCP Org Brain.

No external library code is vendored in this repository. All source code is MIT-licensed.
