"""Classical pseudo-relevance feedback (RM3-style) baseline -- controls for
gains attributable to any retrieval-feedback expansion mechanism, not
specifically to LLM generation. No LLM calls: expand the original query
with terms drawn from the top-k initially retrieved documents' text,
weighted by simple term frequency within that pooled top-k text.
"""
from __future__ import annotations

import re
from collections import Counter

from src.bm25_index import BM25Index

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset("""
a an the of to in and is are was were for on with as by at from this that
it its be or not can will would should could has have had do does did
""".split())


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 2]


def prf_expand(original_query: str, idx: BM25Index, fb_docs: int = 10, fb_terms: int = 10) -> str:
    """RM3-style expansion: retrieve top fb_docs docs for the original
    query, pool their text, pick the fb_terms most frequent (non-stopword)
    terms not already in the query, append them to the original query.
    """
    hits = idx.search(original_query, k=fb_docs)
    counts: Counter[str] = Counter()
    for doc_id, _score in hits:
        text = idx.get_text(doc_id) or ""
        counts.update(_tokenize(text))

    orig_terms = set(_tokenize(original_query))
    top_terms = [t for t, _ in counts.most_common(fb_terms * 2) if t not in orig_terms][:fb_terms]
    return original_query + " " + " ".join(top_terms)
