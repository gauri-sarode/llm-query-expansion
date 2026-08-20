"""Recompute per-query selector-accepted utility from the cached checkpoint
features (same 5-fold CV as selector_experiment.py, same seed) and bucket
by baseline-NDCG quartile, to fill in the MS MARCO column of the
stratified-analysis table. No DB access -- pure sklearn on cached arrays.
"""
from __future__ import annotations

import csv
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

from src.config import CONFIG
from src.selector_experiment import CHECKPOINT_PATH, HARM_EPS

ckpt = np.load(CHECKPOINT_PATH, allow_pickle=True)
X, y_binary, y_utility, groups = ckpt["X"], ckpt["y_binary"], ckpt["y_utility"], ckpt["groups"]

unique_qids = sorted(set(groups))
kf = KFold(n_splits=5, shuffle=True, random_state=CONFIG.seed)
all_test_preds = np.zeros(len(X))
for train_idx, test_idx in kf.split(unique_qids):
    train_qids = {unique_qids[i] for i in train_idx}
    test_qids = {unique_qids[i] for i in test_idx}
    train_mask = np.array([g in train_qids for g in groups])
    test_mask = np.array([g in test_qids for g in groups])
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(X[train_mask], y_binary[train_mask])
    all_test_preds[test_mask] = clf.predict_proba(X[test_mask])[:, 1]

with open("results/oracle_experiment.csv", newline="") as f:
    oracle_rows = list(csv.DictReader(f))

accept_mask = all_test_preds > 0.5
by_query_utility = {}
idx_pos = 0
for row in oracle_rows:
    qid = row["qid"]
    n_cands = len(json.loads(row["naive_candidates"])) + len(json.loads(row["grounded_candidates"]))
    cand_slice = slice(idx_pos, idx_pos + n_cands)
    accepted_utils = y_utility[cand_slice][accept_mask[cand_slice]]
    by_query_utility[qid] = float(accepted_utils.max()) if len(accepted_utils) else 0.0
    idx_pos += n_cands

rows_sorted = sorted(oracle_rows, key=lambda r: float(r["orig_ndcg10"]))
n = len(rows_sorted)
edges = [0, n // 4, n // 2, 3 * n // 4, n]
for qi in range(4):
    bucket = rows_sorted[edges[qi]:edges[qi + 1]]
    sel_gains = [by_query_utility[r["qid"]] for r in bucket]
    print(f"Q{qi+1}: n={len(bucket)} selector_gain={sum(sel_gains)/len(sel_gains):+.4f}")
