"""NDCG@K / Recall@K / MRR via pytrec_eval.

NDCG@10 is the primary metric (TREC DL's graded 0-3 judgments make it the
natural choice; the deep judgment pools are specifically built to support
comparisons like this). Recall@100 and MRR@10 are reported alongside.
"""
from __future__ import annotations

import numpy as np
import pytrec_eval

Qrels = dict[str, dict[str, int]]
Run = dict[str, dict[str, float]]


def _measures(k_values: tuple[int, ...]) -> set[str]:
    ks = ",".join(str(k) for k in k_values)
    return {f"recall.{ks}", f"ndcg_cut.{ks}", "recip_rank"}


def evaluate_run(qrels: Qrels, run: Run, k_values: tuple[int, ...]) -> dict[str, float]:
    """Aggregate metrics averaged over queries present in both qrels and run."""
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, _measures(k_values))
    per_query = evaluator.evaluate(run)
    if not per_query:
        return {}
    metric_names = next(iter(per_query.values())).keys()
    return {
        name: float(np.mean([scores[name] for scores in per_query.values()]))
        for name in metric_names
    }


def evaluate_per_query(qrels: Qrels, run: Run, k_values: tuple[int, ...]) -> dict[str, dict[str, float]]:
    """Per-query metrics, not averaged -- needed for counterfactual utility
    u(q, e_j) = M(R(e_j), q) - M(R(q), q), oracle best-of-m selection, and
    paired significance testing, all of which operate at the query level.
    """
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, _measures(k_values))
    return evaluator.evaluate(run)
