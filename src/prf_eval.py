"""Run the PRF baseline on the exact same query samples already used for
MS MARCO, TREC DL, and FiQA, for direct comparison against the LLM-based
results already reported.
"""
from __future__ import annotations

import csv
import time

import ir_datasets

from src.bm25_index import BM25Index
from src.config import CONFIG
from src.data import load_fiqa
from src.metrics import evaluate_per_query
from src.prf_baseline import prf_expand


def run(name: str, idx: BM25Index, queries: dict, qrels: dict, qids: list[str]) -> None:
    ndcgs = []
    t0 = time.time()
    for i, qid in enumerate(qids):
        qtext = queries[qid]
        rel_docs = {qid: qrels[qid]}
        expanded = prf_expand(qtext, idx)
        hits = idx.search(expanded, k=100)
        run_ = {qid: {d: s for d, s in hits}}
        ndcg = evaluate_per_query(rel_docs, run_, (10,))[qid]["ndcg_cut_10"]
        ndcgs.append(ndcg)
        if (i + 1) % 10 == 0:
            elapsed = time.time() - t0
            print(f"  [{name}] {i+1}/{len(qids)} {elapsed:.0f}s elapsed ({elapsed/(i+1):.1f}s/query)", flush=True)
    mean = sum(ndcgs) / len(ndcgs)
    print(f"{name}: PRF NDCG@10 = {mean:.4f} (n={len(ndcgs)})", flush=True)


def main() -> None:
    # MS MARCO only: PRF is deterministic, so the already-collected TREC DL
    # (0.4381, n=97) and FiQA (0.1599, n=100) numbers from the original run
    # are still valid and are not re-run here.
    with open("results/oracle_experiment.csv", newline="") as f:
        mm_rows = list(csv.DictReader(f))
    mm_qids = [r["qid"] for r in mm_rows]
    ds = ir_datasets.load("msmarco-passage/dev/small")
    mm_queries = {q.query_id: q.text for q in ds.queries_iter()}
    mm_qrels = {}
    for qrel in ds.qrels_iter():
        mm_qrels.setdefault(qrel.query_id, {})[qrel.doc_id] = qrel.relevance
    idx_mm = BM25Index(CONFIG.bm25_db_path)
    run("MS MARCO dev", idx_mm, mm_queries, mm_qrels, mm_qids)


if __name__ == "__main__":
    main()
