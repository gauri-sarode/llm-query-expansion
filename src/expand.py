"""Multi-candidate LLM query expansion: naive (query-only) and grounded
(conditioned on retrieved context). One LLM call generates all m
candidates (structured JSON), not m independent calls -- cheaper, and
lets the prompt assign each candidate a deliberately different function
rather than getting m samples of the same instruction.
"""
from __future__ import annotations

import json
import re

from src.config import CONFIG
from src.llm_client import chat

_CANDIDATE_FUNCTIONS = [
    "terminology normalization (replace informal/ambiguous terms with standard search terminology)",
    "missing concept or attribute expansion (add an important qualifying concept the original query leaves implicit)",
    "lexical synonym alternative (rephrase using different but equivalent vocabulary)",
    "concise intent-preserving rewrite (restate the same intent more precisely, still short and search-style)",
]

_NAIVE_PROMPT = """You are rewriting a search query to help a retrieval system find better results.
Original query: {query}

Generate exactly {m} alternative search queries, each following a different strategy:
{functions}

Each alternative must stay short and search-style (like something a person would type into a search box), not a full sentence or question unless the original was one. Do not change the core intent.

Respond with ONLY a JSON array of {m} strings, no other text. Example: ["alt query 1", "alt query 2", "alt query 3", "alt query 4"]"""

_GROUNDED_PROMPT = """You are rewriting a search query to help a retrieval system find better results.
Original query: {query}

Here is context retrieved by the original query, to help you judge what terminology/concepts are actually relevant in this corpus:
{context}

Generate exactly {m} alternative search queries, each following a different strategy:
{functions}

Ground your rewrites in the retrieved context above where it helps (e.g. use terminology that actually appears in the corpus), but do not copy full sentences from it -- each alternative must stay short and search-style. Do not change the core intent, and do not introduce facts not supported by the original query or the retrieved context.

Respond with ONLY a JSON array of {m} strings, no other text. Example: ["alt query 1", "alt query 2", "alt query 3", "alt query 4"]"""


def _parse_candidates(raw: str, m: int, fallback_query: str) -> list[str]:
    """Best-effort JSON array parse; falls back to the original query
    repeated if the model didn't follow the format (keeps the pipeline
    running rather than crashing a batch run on one bad generation).
    """
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if match:
        try:
            candidates = json.loads(match.group(0))
            candidates = [str(c).strip() for c in candidates if str(c).strip()]
            if candidates:
                while len(candidates) < m:
                    candidates.append(candidates[-1])
                return candidates[:m]
        except (json.JSONDecodeError, ValueError):
            pass
    return [fallback_query] * m


def generate_naive_candidates(query: str, m: int | None = None) -> list[str]:
    m = m or CONFIG.n_expansion_candidates
    functions = "\n".join(f"{i + 1}. {f}" for i, f in enumerate(_CANDIDATE_FUNCTIONS[:m]))
    prompt = _NAIVE_PROMPT.format(query=query, m=m, functions=functions)
    raw = chat(CONFIG.expansion_model, [{"role": "user", "content": prompt}], temperature=0.4, max_tokens=300)
    return _parse_candidates(raw, m, query)


def generate_grounded_candidates(query: str, context_snippets: list[str], m: int | None = None) -> list[str]:
    m = m or CONFIG.n_expansion_candidates
    functions = "\n".join(f"{i + 1}. {f}" for i, f in enumerate(_CANDIDATE_FUNCTIONS[:m]))
    context = "\n".join(f"- {s[:300]}" for s in context_snippets)
    prompt = _GROUNDED_PROMPT.format(query=query, context=context, m=m, functions=functions)
    raw = chat(CONFIG.expansion_model, [{"role": "user", "content": prompt}], temperature=0.4, max_tokens=300)
    return _parse_candidates(raw, m, query)
