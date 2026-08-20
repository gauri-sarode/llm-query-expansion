"""Cheap diagnostic: does the selector's predicted-utility distribution
shift between MS MARCO (training distribution) and TREC DL (held-out)?
Fresh candidate generation on a small TREC DL subset (not the full 97,
to keep this diagnostic cheap), features extracted, trained selector
applied -- compared against the already-cached MS MARCO probabilities.
"""
from __future__ import annotations

import csv
import json
import time

import numpy as np

from src.bm25_index import BM25Index
from src.config import CONFIG
from src.data import load_queries_qrels
from src.expand import generate_grounded_candidates, generate_naive_candidates
from src.metrics import evaluate_per_query
from src.selector_experiment import _features
from src.trecdl_eval import train_selector, load_trecdl

N_SUBSET = 25


def main() -> None:
    idx = BM25Index(CONFIG.bm25_db_path)
    clf = train_selector(idx)

    # MS MARCO in-distribution predicted-probability distribution (free -- cached features)
    data = np.load("results/msmarco_train_features.npz")
    mm_probs = clf.predict_proba(data["X"])[:, 1]

    # Fresh TREC DL subset, not reusing the already-processed 97 (avoid double
    # counting) -- but since we only need probabilities, not held-out ranking
    # correctness, reusing the same 97 queries is fine here; we just haven't
    # persisted their features. Take the first N_SUBSET for a cheap read.
    queries, qrels, _year = load_trecdl()
    judged_qids = sorted([qid for qid in queries if qid in qrels])[:N_SUBSET]
    print(f"Extracting features for {len(judged_qids)} TREC DL queries (fresh generation)...", flush=True)

    trec_probs = []
    t0 = time.time()
    for i, qid in enumerate(judged_qids):
        qtext = queries[qid]
        orig_hits = idx.search(qtext, k=100)
        context = [idx.get_text(d) or "" for d, _ in orig_hits[:3]]
        try:
            naive = generate_naive_candidates(qtext)
            grounded = generate_grounded_candidates(qtext, context)
        except Exception as exc:  # noqa: BLE001
            print(f"qid={qid} generation FAILED: {exc}", flush=True)
            continue
        all_candidates = naive + grounded
        feats = []
        for cand_text in all_candidates:
            hits = idx.search(cand_text, k=100)
            feats.append(_features(orig_hits, hits, qtext, cand_text))
        probs = clf.predict_proba(np.array(feats))[:, 1]
        trec_probs.extend(probs.tolist())
        print(f"[{i+1}/{len(judged_qids)}] {time.time()-t0:.0f}s elapsed", flush=True)

    trec_probs = np.array(trec_probs)

    def describe(name, arr):
        print(f"{name}: n={len(arr)} mean={arr.mean():.4f} std={arr.std():.4f} "
              f"median={np.median(arr):.4f} p10={np.percentile(arr,10):.4f} p90={np.percentile(arr,90):.4f} "
              f"frac>0.5={np.mean(arr>0.5):.4f}")

    print("\n=== Selector predicted-probability distribution ===")
    describe("MS MARCO (in-distribution, n=800 pairs, cached)", mm_probs)
    describe(f"TREC DL (held-out, fresh, n={len(trec_probs)} pairs)", trec_probs)

    # Simple two-sample KS-style comparison (no scipy dependency assumed available)
    from sklearn.metrics import roc_auc_score
    combined = np.concatenate([mm_probs, trec_probs])
    labels = np.concatenate([np.zeros(len(mm_probs)), np.ones(len(trec_probs))])
    separability = roc_auc_score(labels, combined)
    print(f"\nDistribution separability (AUROC of MS-MARCO-vs-TREC-DL as a binary label, "
          f"using predicted prob as the score): {separability:.4f}")
    print("(0.5 = distributions indistinguishable; closer to 0 or 1 = distributions clearly shifted)")


if __name__ == "__main__":
    main()
