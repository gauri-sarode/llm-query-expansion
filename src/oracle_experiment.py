"""Best-of-4 oracle GO/NO-GO checkpoint. The decisive early experiment:
generate naive + grounded 4-candidate expansions for a dev query sample,
retrieve with each, and compute the four numbers that decide whether the
rest of the plan proceeds:

  Original BM25 | Unconditional expansion (RRF of all candidates) |
  Best single candidate (avg) | Best-of-4 oracle (per-query max)

plus % helped / unchanged / harmed (oracle vs. original, per query).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time

import ir_datasets

from src.bm25_index import BM25Index
from src.config import CONFIG
from src.expand import generate_grounded_candidates, generate_naive_candidates
from src.metrics import evaluate_per_query

HARM_EPS = 1e-6  # NDCG deltas below this magnitude count as "unchanged", not float noise


def rrf_fuse(rankings: list[list[tuple[str, float]]], k: int = 60, top_k: int = 100) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, (doc_id, _score) in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return dict(sorted(scores.items(), key=lambda kv: -kv[1])[:top_k])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-queries", type=int, default=500)
    parser.add_argument("--top-k-retrieve", type=int, default=100)
    parser.add_argument("--context-k", type=int, default=3, help="how many top BM25 hits to show the grounded generator")
    parser.add_argument("--out", default=os.path.join(CONFIG.results_dir, "oracle_experiment.csv"))
    args = parser.parse_args()

    os.makedirs(CONFIG.results_dir, exist_ok=True)

    print("Loading MS MARCO dev queries/qrels...", flush=True)
    ds = ir_datasets.load("msmarco-passage/dev/small")
    all_queries = {q.query_id: q.text for q in ds.queries_iter()}
    qrels: dict[str, dict[str, int]] = {}
    for qrel in ds.qrels_iter():
        qrels.setdefault(qrel.query_id, {})[qrel.doc_id] = qrel.relevance

    judged_qids = [qid for qid in all_queries if qid in qrels]
    sample_qids = random.Random(CONFIG.seed).sample(judged_qids, k=min(args.n_queries, len(judged_qids)))
    print(f"Sampled {len(sample_qids)} judged dev queries (seed={CONFIG.seed})", flush=True)

    idx = BM25Index(CONFIG.bm25_db_path)
    fieldnames = ["qid", "query", "orig_ndcg10", "unconditional_ndcg10", "avg_candidate_ndcg10",
                  "oracle_ndcg10", "outcome", "naive_candidates", "grounded_candidates", "candidate_ndcgs"]
    # Write incrementally, one row per query, flushed immediately -- a killed/
    # crashed run keeps everything computed so far instead of losing it all
    # (this cost ~2.2hrs of lost compute once already; not repeating that).
    write_header = not os.path.exists(args.out)
    out_f = open(args.out, "a", newline="")
    writer = csv.DictWriter(out_f, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()
        out_f.flush()

    already_done = set()
    if not write_header:
        with open(args.out, newline="") as f:
            already_done = {row["qid"] for row in csv.DictReader(f)}
        print(f"Resuming: {len(already_done)} queries already done, skipping them.", flush=True)

    rows = []
    t0 = time.time()

    for i, qid in enumerate(sample_qids):
        if qid in already_done:
            continue
        qtext = all_queries[qid]
        rel_docs = {qid: qrels[qid]}

        orig_hits = idx.search(qtext, k=args.top_k_retrieve)
        orig_run = {qid: {d: s for d, s in orig_hits}}
        orig_ndcg = evaluate_per_query(rel_docs, orig_run, (10,))[qid]["ndcg_cut_10"]

        context = [idx.get_text(d) or "" for d, _ in orig_hits[: args.context_k]]

        try:
            naive_candidates = generate_naive_candidates(qtext)
            grounded_candidates = generate_grounded_candidates(qtext, context)
        except Exception as exc:  # noqa: BLE001 - keep the batch run alive on a single bad generation
            print(f"[{i+1}/{len(sample_qids)}] qid={qid} generation FAILED: {exc}", flush=True)
            naive_candidates = [qtext] * CONFIG.n_expansion_candidates
            grounded_candidates = [qtext] * CONFIG.n_expansion_candidates

        all_candidates = naive_candidates + grounded_candidates
        candidate_hits = [idx.search(c, k=args.top_k_retrieve) for c in all_candidates]
        candidate_ndcgs = []
        for cand_text, hits in zip(all_candidates, candidate_hits):
            run = {qid: {d: s for d, s in hits}}
            ndcg = evaluate_per_query(rel_docs, run, (10,))[qid]["ndcg_cut_10"]
            candidate_ndcgs.append(ndcg)

        unconditional_run = {qid: rrf_fuse([orig_hits] + candidate_hits, top_k=args.top_k_retrieve)}
        unconditional_ndcg = evaluate_per_query(rel_docs, unconditional_run, (10,))[qid]["ndcg_cut_10"]

        best_candidate_ndcg = max(candidate_ndcgs)
        avg_candidate_ndcg = sum(candidate_ndcgs) / len(candidate_ndcgs)

        delta = best_candidate_ndcg - orig_ndcg
        outcome = "helped" if delta > HARM_EPS else ("harmed" if delta < -HARM_EPS else "unchanged")

        row = {
            "qid": qid, "query": qtext,
            "orig_ndcg10": orig_ndcg,
            "unconditional_ndcg10": unconditional_ndcg,
            "avg_candidate_ndcg10": avg_candidate_ndcg,
            "oracle_ndcg10": best_candidate_ndcg,
            "outcome": outcome,
            "naive_candidates": json.dumps(naive_candidates),
            "grounded_candidates": json.dumps(grounded_candidates),
            "candidate_ndcgs": json.dumps(candidate_ndcgs),
        }
        writer.writerow(row)
        out_f.flush()
        os.fsync(out_f.fileno())
        rows.append(row)

        n_done = len(already_done) + len(rows)
        if n_done % 10 == 0 or (i + 1) == len(sample_qids):
            elapsed = time.time() - t0
            rate = elapsed / len(rows) if rows else 0
            print(f"[{n_done}/{len(sample_qids)}] {elapsed:.0f}s elapsed this session ({rate:.1f}s/query)", flush=True)

    out_f.close()
    print(f"\nDone -> {args.out}", flush=True)

    with open(args.out, newline="") as f:
        all_rows = list(csv.DictReader(f))
    for r in all_rows:
        for k in ("orig_ndcg10", "unconditional_ndcg10", "avg_candidate_ndcg10", "oracle_ndcg10"):
            r[k] = float(r[k])

    n = len(all_rows)
    orig_mean = sum(r["orig_ndcg10"] for r in all_rows) / n
    uncond_mean = sum(r["unconditional_ndcg10"] for r in all_rows) / n
    avg_cand_mean = sum(r["avg_candidate_ndcg10"] for r in all_rows) / n
    oracle_mean = sum(r["oracle_ndcg10"] for r in all_rows) / n
    helped = sum(1 for r in all_rows if r["outcome"] == "helped") / n
    harmed = sum(1 for r in all_rows if r["outcome"] == "harmed") / n
    unchanged = sum(1 for r in all_rows if r["outcome"] == "unchanged") / n

    print(f"\n=== GO/NO-GO summary (n={n}) ===")
    print(f"Original BM25 NDCG@10:        {orig_mean:.4f}")
    print(f"Unconditional (RRF) NDCG@10:  {uncond_mean:.4f}")
    print(f"Best single candidate (avg):  {avg_cand_mean:.4f}")
    print(f"Best-of-4 oracle NDCG@10:     {oracle_mean:.4f}")
    print(f"% helped:    {100*helped:.1f}%")
    print(f"% unchanged: {100*unchanged:.1f}%")
    print(f"% harmed:    {100*harmed:.1f}%")


if __name__ == "__main__":
    main()
