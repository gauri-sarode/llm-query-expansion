"""Central, config-driven knobs for the experiment skeleton.

Primary dataset: MS MARCO Passage + TREC DL 2019/2020 (deep, graded
judgments). Cross-domain: FiQA-2018. Retrievers are BM25 (SQLite FTS5 --
see src/bm25_index.py) and a dense encoder (default E5-base-v2, prefix
config below). No retriever fine-tuning for the first submission; expansion
is a retrieval-decision problem (gate + candidate selection), not a
training objective on the retriever itself.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Config:
    # "msmarco-passage/trec-dl-2019/judged", "msmarco-passage/trec-dl-2020/judged",
    # or "beir/fiqa/test" for the cross-domain set.
    dataset: str = os.getenv("QE_DATASET", "msmarco-passage/trec-dl-2019/judged")

    data_dir: str = os.getenv("QE_DATA_DIR", "data")
    results_dir: str = os.getenv("QE_RESULTS_DIR", "results")

    seed: int = int(os.getenv("QE_SEED", "42"))
    k_values: tuple[int, ...] = field(default_factory=lambda: (10, 100))

    # BM25 via SQLite FTS5 -- no JVM, disk-backed, scales to the full 8.8M
    # passage corpus (rank_bm25's in-memory index does not: ~38GB
    # extrapolated RAM need vs. 16GB available on this machine; Pyserini/
    # Lucene works but crashed the JVM natively on this machine's JDK, see
    # project history). One index file per dataset's underlying corpus.
    bm25_db_path: str = os.getenv("QE_BM25_DB_PATH", "data/bm25_index.sqlite3")

    dual_encoder_model: str = os.getenv("QE_DUAL_ENCODER_MODEL", "intfloat/e5-base-v2")
    dual_encoder_query_prefix: str = os.getenv("QE_QUERY_PREFIX", "query: ")
    dual_encoder_doc_prefix: str = os.getenv("QE_DOC_PREFIX", "passage: ")

    # LLM backend for expansion generation. Same provider abstraction as
    # the prior project (src/llm_client.py, ported verbatim): "ollama"
    # (local, free) by default, "huggingface" and "anthropic" available.
    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama")
    expansion_model: str = os.getenv("EXPANSION_MODEL", os.getenv("HF_MODEL", "phi4-mini"))

    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    hf_api_token: str | None = os.getenv("HF_API_TOKEN")
    hf_api_url: str = os.getenv("HF_API_URL", "https://router.huggingface.co/v1/chat/completions")
    anthropic_api_key: str | None = os.getenv("ANTHROPIC_API_KEY")

    # Multi-candidate expansion: m candidates per query, each a different
    # deliberate function (terminology normalization, missing-concept
    # expansion, lexical synonym alternative, intent-preserving rewrite) --
    # not m independent samples of the same prompt.
    n_expansion_candidates: int = int(os.getenv("QE_N_CANDIDATES", "4"))

    # Utility gate threshold epsilon: minimum predicted retrieval gain
    # (post-expansion NDCG@10 - original NDCG@10) for a candidate to be
    # accepted rather than rejected. Tuned later against oracle headroom;
    # this default is a placeholder until the go/no-go checkpoint result.
    utility_epsilon: float = float(os.getenv("QE_UTILITY_EPSILON", "0.0"))


CONFIG = Config()
