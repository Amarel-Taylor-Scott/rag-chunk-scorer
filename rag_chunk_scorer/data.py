"""Synthetic markdown corpus with known-relevant passages.

Each document is markdown with several paragraphs. For each query we record
the global chunk index (as produced by ParagraphChunker) of the passage that
should be retrieved, so recall@k is measurable.
"""

from typing import List, Tuple


# (doc_id, markdown text)
DOCS = [
    (
        "geography",
        "# World Geography\n\n"
        "The capital of France is Paris, a city known for the Eiffel Tower.\n\n"
        "Mount Everest is the highest peak in the Himalayas and stands in Nepal.\n\n"
        "The Amazon River flows through South America and is the largest by volume.\n",
    ),
    (
        "science",
        "# Basic Science\n\n"
        "Water is composed of hydrogen and oxygen atoms bonded together.\n\n"
        "Photosynthesis converts sunlight into chemical energy in green plants.\n\n"
        "The speed of light in a vacuum is approximately 299792458 meters per second.\n",
    ),
    (
        "history",
        "# Brief History\n\n"
        "The Roman Empire fell in 476 AD after centuries of dominance in Europe.\n\n"
        "The printing press was invented by Johannes Gutenberg around 1440.\n\n"
        "World War II ended in 1945 following the surrender of the Axis powers.\n",
    ),
]


# (query, set of (doc_id, paragraph_index_zero_based) that are relevant)
# NOTE: each document's "# Heading" is paragraph 0, so body paragraphs start
# at index 1.
QUERIES = [
    ("What is the capital of France?", {("geography", 1)}),
    ("Who invented the printing press?", {("history", 2)}),
    ("What is the speed of light?", {("science", 3)}),
    ("Where does the Amazon River flow?", {("geography", 3)}),
]


def make_corpus():
    """Return (docs, queries).

    - docs: list of (doc_id, markdown_text)
    - queries: list of (query_text, relevant_paragraph_keys) where a key is
      (doc_id, paragraph_index) into the paragraphs of that document.
    """
    return list(DOCS), list(QUERIES)