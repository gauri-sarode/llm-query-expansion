"""Scale-up: train the selector on MS MARCO dev (from oracle_experiment.csv,
reusing stored candidates -- no new LLM calls), then evaluate on TREC DL
2019+2020 (held-out, never trained on) with fresh candidate generation.
This is the paper's actual main-results-table run.
"""
from __future__ import annotations

import csv
import json
import os
import time

import ir_datasets
import numpy as np
from sklearn.linear_model import LogisticRegression

from src.bm25_index import BM25Index
from src.config import CONFIG
from src.expand import generate_grounded_candidates, generate_naive_candidates
from src.metrics import evaluate_per_query
from src.selector_experiment import FEATURE_NAMES, _features
from src.oracle_experiment import rrf_fuse, HARM_EPS

MSMARCO_FEATURES_CACHE = "results/msmarco_train_features.npz"


def train_selector(idx: BM25Index) -> LogisticRegression:
    if os.path.exists(MSMARCO_FEATURES_CACHE):
        print(f"Loading cached MS MARCO training features from {MSMARCO_FEATURES_CACHE}", flush=True)
        data = np.load(MSMARCO_FEATURES_CACHE)
        X, y = data["X"], data["y"]
    else:
        with open("results/oracle_experiment.csv", newline="") as f:
            oracle_rows = list(csv.DictReader(f))

        X, y = [], []
        print(f"Extracting MS MARCO training features ({len(oracle_rows)} queries x 8 candidates)...", flush=True)
        t0 = time.time()
        for i, row in enumerate(oracle_rows):
            qtext = row["query"]
            orig_hits = idx.search(qtext, k=100)
            orig_ndcg = float(row["orig_ndcg10"])
            all_candidates = json.loads(row["naive_candidates"]) + json.loads(row["grounded_candidates"])
            candidate_ndcgs = json.loads(row["candidate_ndcgs"])
            for cand_text, cand_ndcg in zip(all_candidates, candidate_ndcgs):
                cand_hits = idx.search(cand_text, k=100)
                X.append(_features(orig_hits, cand_hits, qtext, cand_text))
                y.append(1 if (cand_ndcg - orig_ndcg) > HARM_EPS else 0)
            if (i + 1) % 25 == 0:
                elapsed = time.time() - t0
                print(f"  [{i+1}/{len(oracle_rows)}] {elapsed:.0f}s elapsed ({elapsed/(i+1):.1f}s/query)", flush=True)
        X, y = np.array(X), np.array(y)
        os.makedirs("results", exist_ok=True)
        np.savez(MSMARCO_FEATURES_CACHE, X=X, y=y)
        print(f"Cached training features -> {MSMARCO_FEATURES_CACHE}", flush=True)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X, y)
    print(f"Trained on {len(X)} pairs, {y.mean()*100:.1f}% positive.", flush=True)
    for name, coef in zip(FEATURE_NAMES, clf.coef_[0]):
        print(f"  {name}: {coef:+.4f}")
    return clf


def load_trecdl() -> tuple[dict[str, str], dict[str, dict[str, int]], dict[str, str]]:
    """Returns (queries, qrels, year_by_qid) for TREC DL 2019+2020 combined."""
    queries, qrels, year_by_qid = {}, {}, {}
    for name, year in [("msmarco-passage/trec-dl-2019/judged", "2019"),
                        ("msmarco-passage/trec-dl-2020/judged", "2020")]:
        ds = ir_datasets.load(name)
        for q in ds.queries_iter():
            queries[q.query_id] = q.text
            year_by_qid[q.query_id] = year
        for qrel in ds.qrels_iter():
            qrels.setdefault(qrel.query_id, {})[qrel.doc_id] = qrel.relevance
    return queries, qrels, year_by_qid


def main() -> None:
    idx = BM25Index(CONFIG.bm25_db_path)
    clf = train_selector(idx)

    queries, qrels, year_by_qid = load_trecdl()
    print(f"\nTREC DL 2019+2020: {len(queries)} queries", flush=True)

    rows = []
    out_path = "results/trecdl_main_results.csv"
    fieldnames = ["qid", "year", "orig_ndcg10", "orig_recall100",
                  "naive_rrf_ndcg10", "grounded_rrf_ndcg10", "all8_rrf_ndcg10",
                  "selector_ndcg10", "oracle_ndcg10", "n_accepted"]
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
    for qid, qtext in queries.items():
        if qid not in qrels or qid in already_done:
            continue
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
        candidate_ndcgs = []
        candidate_feats = []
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
            "qid": qid, "year": year_by_qid[qid],
            "orig_ndcg10": orig_metrics["ndcg_cut_10"], "orig_recall100": orig_metrics["recall_100"],
            "naive_rrf_ndcg10": naive_rrf_ndcg, "grounded_rrf_ndcg10": grounded_rrf_ndcg,
            "all8_rrf_ndcg10": all8_rrf_ndcg, "selector_ndcg10": selector_ndcg,
            "oracle_ndcg10": max(candidate_ndcgs), "n_accepted": len(accepted_idx),
        }
        writer.writerow(row)
        out_f.flush()
        os.fsync(out_f.fileno())
        rows.append(row)
        n_done += 1

        if n_done % 10 == 0:
            elapsed = time.time() - t0
            print(f"[{n_done}/{len(qrels)}] {elapsed:.0f}s this session ({elapsed/len(rows):.1f}s/query)", flush=True)

    out_f.close()
    print(f"\nDone -> {out_path}", flush=True)

    with open(out_path, newline="") as f:
        all_rows = list(csv.DictReader(f))
    for r in all_rows:
        for k in fieldnames[2:]:
            r[k] = float(r[k])

    for label, subset in [("ALL", all_rows),
                           ("2019", [r for r in all_rows if r["year"] == "2019"]),
                           ("2020", [r for r in all_rows if r["year"] == "2020"])]:
        if not subset:
            continue
        n = len(subset)
        print(f"\n=== TREC DL {label} (n={n}) ===")
        print(f"Original:              {sum(r['orig_ndcg10'] for r in subset)/n:.4f}")
        print(f"Naive + RRF:            {sum(r['naive_rrf_ndcg10'] for r in subset)/n:.4f}")
        print(f"Grounded + RRF:         {sum(r['grounded_rrf_ndcg10'] for r in subset)/n:.4f}")
        print(f"All-8 unconditional RRF:{sum(r['all8_rrf_ndcg10'] for r in subset)/n:.4f}")
        print(f"Selector:               {sum(r['selector_ndcg10'] for r in subset)/n:.4f}")
        print(f"Oracle:                 {sum(r['oracle_ndcg10'] for r in subset)/n:.4f}")


if __name__ == "__main__":
    main()
