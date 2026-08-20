"""Third evaluation regime: FiQA-2018 (BEIR, 57K docs, 648 test queries),
using the MS MARCO-trained selector (never retrained/tuned on FiQA) --
same protocol as src/trecdl_eval.py.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import time

import numpy as np

from src.bm25_index import BM25Index
from src.config import CONFIG
from src.data import load_fiqa
from src.expand import generate_grounded_candidates, generate_naive_candidates
from src.metrics import evaluate_per_query
from src.selector_experiment import _features
from src.oracle_experiment import rrf_fuse
from src.trecdl_eval import train_selector

FIQA_DB_PATH = "data/fiqa_bm25_index.sqlite3"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-queries", type=int, default=100)
    args = parser.parse_args()

    trecdl_idx = BM25Index(CONFIG.bm25_db_path)
    clf = train_selector(trecdl_idx)

    idx = BM25Index(FIQA_DB_PATH)
    _corpus, queries, qrels = load_fiqa("test")
    judged_qids = [qid for qid in queries if qid in qrels]
    sample_qids = random.Random(CONFIG.seed).sample(judged_qids, k=min(args.n_queries, len(judged_qids)))
    print(f"\nFiQA-2018 test: sampled {len(sample_qids)} of {len(judged_qids)} judged queries", flush=True)

    out_path = "results/fiqa_main_results.csv"
    fieldnames = ["qid", "orig_ndcg10", "orig_recall100", "naive_rrf_ndcg10",
                  "grounded_rrf_ndcg10", "all8_rrf_ndcg10", "selector_ndcg10",
                  "oracle_ndcg10", "n_accepted"]
    write_header = not os.path.exists(out_path)
    out_f = open(out_path, "a", newline="")
    writer = csv.DictWriter(out_f, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()
        out_f.flush()
    already_done = set()
    if not write_header:
        with open(out_path, newline="") as f:
            already_done = {r["qid"] for r in csv.DictReader(f)}
        print(f"Resuming: {len(already_done)} already done.", flush=True)

    t0 = time.time()
    n_done = len(already_done)
    n_session = 0
    for qid in sample_qids:
        if qid in already_done:
            continue
        qtext = queries[qid]
        rel_docs = {qid: qrels[qid]}

        orig_hits = idx.search(qtext, k=100)
        orig_run = {qid: {d: s for d, s in orig_hits}}
        orig_metrics = evaluate_per_query(rel_docs, orig_run, (10, 100))[qid]

        context = [idx.get_text(d) or "" for d, _ in orig_hits[:3]]
        try:
            naive_candidates = generate_naive_candidates(qtext)
            grounded_candidates = generate_grounded_candidates(qtext, context)
        except Exception as exc:  # noqa: BLE001
            print(f"qid={qid} generation FAILED: {exc}", flush=True)
            naive_candidates = [qtext] * CONFIG.n_expansion_candidates
            grounded_candidates = [qtext] * CONFIG.n_expansion_candidates

        all_candidates = naive_candidates + grounded_candidates
        candidate_hits = [idx.search(c, k=100) for c in all_candidates]
        candidate_ndcgs, candidate_feats = [], []
        for cand_text, hits in zip(all_candidates, candidate_hits):
            run = {qid: {d: s for d, s in hits}}
            ndcg = evaluate_per_query(rel_docs, run, (10,))[qid]["ndcg_cut_10"]
            candidate_ndcgs.append(ndcg)
            candidate_feats.append(_features(orig_hits, hits, qtext, cand_text))

        naive_rrf = rrf_fuse([orig_hits] + candidate_hits[:4], top_k=100)
        grounded_rrf = rrf_fuse([orig_hits] + candidate_hits[4:], top_k=100)
        all8_rrf = rrf_fuse([orig_hits] + candidate_hits, top_k=100)
        naive_rrf_ndcg = evaluate_per_query(rel_docs, {qid: naive_rrf}, (10,))[qid]["ndcg_cut_10"]
        grounded_rrf_ndcg = evaluate_per_query(rel_docs, {qid: grounded_rrf}, (10,))[qid]["ndcg_cut_10"]
        all8_rrf_ndcg = evaluate_per_query(rel_docs, {qid: all8_rrf}, (10,))[qid]["ndcg_cut_10"]

        accept_probs = clf.predict_proba(np.array(candidate_feats))[:, 1]
        accepted_idx = [i for i, p in enumerate(accept_probs) if p > 0.5]
        if accepted_idx:
            selector_run = rrf_fuse([orig_hits] + [candidate_hits[i] for i in accepted_idx], top_k=100)
        else:
            selector_run = {d: s for d, s in orig_hits}
        selector_ndcg = evaluate_per_query(rel_docs, {qid: selector_run}, (10,))[qid]["ndcg_cut_10"]

        row = {
            "qid": qid,
            "orig_ndcg10": orig_metrics["ndcg_cut_10"], "orig_recall100": orig_metrics["recall_100"],
            "naive_rrf_ndcg10": naive_rrf_ndcg, "grounded_rrf_ndcg10": grounded_rrf_ndcg,
            "all8_rrf_ndcg10": all8_rrf_ndcg, "selector_ndcg10": selector_ndcg,
            "oracle_ndcg10": max(candidate_ndcgs), "n_accepted": len(accepted_idx),
        }
        writer.writerow(row)
        out_f.flush()
        os.fsync(out_f.fileno())
        n_done += 1
        n_session += 1

        if n_done % 10 == 0:
            elapsed = time.time() - t0
            print(f"[{n_done}/{len(sample_qids)}] {elapsed:.0f}s this session ({elapsed/n_session:.1f}s/query)", flush=True)

    out_f.close()
    print(f"\nDone -> {out_path}", flush=True)

    with open(out_path, newline="") as f:
        all_rows = list(csv.DictReader(f))
    for r in all_rows:
        for k in fieldnames[1:]:
            r[k] = float(r[k])

    n = len(all_rows)
    orig = sum(r["orig_ndcg10"] for r in all_rows) / n
    oracle = sum(r["oracle_ndcg10"] for r in all_rows) / n
    headroom = oracle - orig
    print(f"\n=== FiQA-2018 (n={n}) ===")
    print(f"Original:               {orig:.4f}")
    print(f"Naive + RRF:            {sum(r['naive_rrf_ndcg10'] for r in all_rows)/n:.4f}")
    print(f"Grounded + RRF:         {sum(r['grounded_rrf_ndcg10'] for r in all_rows)/n:.4f}")
    print(f"All-8 unconditional RRF:{sum(r['all8_rrf_ndcg10'] for r in all_rows)/n:.4f}")
    print(f"Selector:               {sum(r['selector_ndcg10'] for r in all_rows)/n:.4f}")
    print(f"Oracle:                 {oracle:.4f}")
    print(f"Headroom: {headroom:.4f}")
    sel_recovery = (sum(r['selector_ndcg10'] for r in all_rows)/n - orig) / headroom if headroom else float('nan')
    print(f"Selector headroom recovery: {100*sel_recovery:.1f}%")


if __name__ == "__main__":
    main()
