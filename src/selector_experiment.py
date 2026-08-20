"""Lightweight utility selector, trained/evaluated on the oracle
experiment's already-generated candidates (src/oracle_experiment.py) --
reuses stored candidate text, no new LLM calls, only re-retrieval to
extract retrieval-state-diff features per (query, candidate) pair.

Minimum viable method per the 48-hour plan: NOT a neural gate, NOT the
four-feature-family architecture -- logistic regression on simple
retrieval-state-diff features, 5-fold cross-validated given the small
(n=100 query) sample.
"""
from __future__ import annotations

import csv
import json
import os
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import KFold

from src.bm25_index import BM25Index
from src.config import CONFIG

_TOKEN_RE = re.compile(r"[a-z0-9]+")
HARM_EPS = 1e-6


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _features(orig_hits: list[tuple[str, float]], cand_hits: list[tuple[str, float]],
              orig_query: str, cand_text: str) -> list[float]:
    orig_ids = [d for d, _ in orig_hits]
    cand_ids = [d for d, _ in cand_hits]
    orig_scores = [s for _, s in orig_hits]
    cand_scores = [s for _, s in cand_hits]

    top1_change = (cand_scores[0] if cand_scores else 0.0) - (orig_scores[0] if orig_scores else 0.0)
    topk = min(10, len(orig_scores), len(cand_scores))
    mean_change = (
        (sum(cand_scores[:topk]) / topk if topk else 0.0)
        - (sum(orig_scores[:topk]) / topk if topk else 0.0)
    )
    cand_margin = (cand_scores[0] - cand_scores[1]) if len(cand_scores) > 1 else 0.0
    overlap = _jaccard(set(orig_ids[:10]), set(cand_ids[:10]))
    lex_sim = _jaccard(_tokenize(orig_query), _tokenize(cand_text))
    # crude retrieval-result coherence: how tightly clustered the candidate's own top scores are
    coherence = 1.0 / (1.0 + (max(cand_scores[:10]) - min(cand_scores[:10])) if cand_scores[:10] else 1.0)

    return [top1_change, mean_change, cand_margin, overlap, lex_sim, coherence]


FEATURE_NAMES = ["top1_score_change", "topk_mean_score_change", "candidate_margin",
                  "result_overlap_jaccard", "lexical_similarity", "candidate_coherence"]


CHECKPOINT_PATH = "results/selector_features_checkpoint.npz"


def main() -> None:
    idx = BM25Index(CONFIG.bm25_db_path)

    with open("results/oracle_experiment.csv", newline="") as f:
        oracle_rows = list(csv.DictReader(f))

    X, y_binary, y_utility, groups = [], [], [], []
    start_i = 0
    if os.path.exists(CHECKPOINT_PATH):
        ckpt = np.load(CHECKPOINT_PATH, allow_pickle=True)
        X = list(ckpt["X"])
        y_binary = list(ckpt["y_binary"])
        y_utility = list(ckpt["y_utility"])
        groups = list(ckpt["groups"])
        start_i = int(ckpt["next_i"])
        print(f"Resuming from checkpoint: {start_i}/{len(oracle_rows)} queries already done "
              f"({len(X)} pairs).", flush=True)

    print(f"Re-retrieving to extract features for {len(oracle_rows)} queries x 8 candidates...", flush=True)
    for i, row in enumerate(oracle_rows):
        if i < start_i:
            continue
        qid, qtext = row["qid"], row["query"]
        orig_hits = idx.search(qtext, k=100)
        orig_ndcg = float(row["orig_ndcg10"])

        all_candidates = json.loads(row["naive_candidates"]) + json.loads(row["grounded_candidates"])
        candidate_ndcgs = json.loads(row["candidate_ndcgs"])

        for cand_text, cand_ndcg in zip(all_candidates, candidate_ndcgs):
            cand_hits = idx.search(cand_text, k=100)
            feats = _features(orig_hits, cand_hits, qtext, cand_text)
            utility = cand_ndcg - orig_ndcg
            X.append(feats)
            y_utility.append(utility)
            y_binary.append(1 if utility > HARM_EPS else 0)
            groups.append(qid)

        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(oracle_rows)} queries done", flush=True)
            np.savez(
                CHECKPOINT_PATH,
                X=np.array(X), y_binary=np.array(y_binary),
                y_utility=np.array(y_utility), groups=np.array(groups),
                next_i=i + 1,
            )

    X = np.array(X)
    y_binary = np.array(y_binary)
    y_utility = np.array(y_utility)
    groups = np.array(groups)
    print(f"\n{len(X)} (query, candidate) pairs, {y_binary.mean()*100:.1f}% positive utility", flush=True)

    unique_qids = sorted(set(groups))
    kf = KFold(n_splits=5, shuffle=True, random_state=CONFIG.seed)
    fold_aurocs, fold_auprcs = [], []
    all_test_preds = np.zeros(len(X))

    for train_qids_idx, test_qids_idx in kf.split(unique_qids):
        train_qids = {unique_qids[i] for i in train_qids_idx}
        test_qids = {unique_qids[i] for i in test_qids_idx}
        train_mask = np.array([g in train_qids for g in groups])
        test_mask = np.array([g in test_qids for g in groups])

        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        clf.fit(X[train_mask], y_binary[train_mask])
        preds = clf.predict_proba(X[test_mask])[:, 1]
        all_test_preds[test_mask] = preds

        if len(set(y_binary[test_mask])) > 1:
            fold_aurocs.append(roc_auc_score(y_binary[test_mask], preds))
            fold_auprcs.append(average_precision_score(y_binary[test_mask], preds))

    print(f"\n=== Selector quality (5-fold CV, n={len(X)} candidate pairs) ===")
    print(f"AUROC: {np.mean(fold_aurocs):.4f} (+/- {np.std(fold_aurocs):.4f})")
    print(f"AUPRC: {np.mean(fold_auprcs):.4f} (+/- {np.std(fold_auprcs):.4f}) [base rate: {y_binary.mean():.4f}]")

    clf_full = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X, y_binary)
    print(f"\nStandardized-scale coefficients (raw, not standardized -- directional only):")
    for name, coef in zip(FEATURE_NAMES, clf_full.coef_[0]):
        print(f"  {name}: {coef:+.4f}")

    # Simulate: accept candidates the CV-held-out selector scored > 0.5, per query,
    # and see what fraction of the oracle gain that recovers.
    print(f"\n=== Selector-driven acceptance: recovered oracle gain ===")
    accept_mask = all_test_preds > 0.5
    by_query_max_accepted_utility = {}
    idx_pos = 0
    for row in oracle_rows:
        qid = row["qid"]
        n_cands = len(json.loads(row["naive_candidates"])) + len(json.loads(row["grounded_candidates"]))
        cand_slice = slice(idx_pos, idx_pos + n_cands)
        accepted_utils = y_utility[cand_slice][accept_mask[cand_slice]]
        by_query_max_accepted_utility[qid] = float(accepted_utils.max()) if len(accepted_utils) else 0.0
        idx_pos += n_cands

    orig_mean = np.mean([float(r["orig_ndcg10"]) for r in oracle_rows])
    oracle_mean = np.mean([float(r["oracle_ndcg10"]) for r in oracle_rows])
    selector_mean = np.mean([float(r["orig_ndcg10"]) + by_query_max_accepted_utility[r["qid"]] for r in oracle_rows])
    n_accept_any = sum(1 for v in by_query_max_accepted_utility.values() if v > 0)

    print(f"Original:                {orig_mean:.4f}")
    print(f"Selector (best accepted, held-out CV): {selector_mean:.4f}")
    print(f"Oracle:                  {oracle_mean:.4f}")
    print(f"Gap recovered: {100*(selector_mean-orig_mean)/(oracle_mean-orig_mean):.1f}% of oracle headroom")
    print(f"Queries where selector accepted >=1 helpful candidate: {n_accept_any}/{len(oracle_rows)}")


if __name__ == "__main__":
    main()
