"""Quartile-stratified analysis: bucket queries by baseline (original-query)
NDCG@10, then report oracle/unconditional/selector gain per bucket. Tests
directly whether expansion utility depends systematically on baseline
retrieval strength -- the hypothesis suggested by the Spearman correlation
already in the paper (Section 7.6). Pure post-hoc analysis on already-
collected CSVs: no new LLM calls, no new retrieval.
"""
from __future__ import annotations

import csv
import json


def quartiles(rows: list[dict], key: str) -> list[list[dict]]:
    rows_sorted = sorted(rows, key=lambda r: float(r[key]))
    n = len(rows_sorted)
    edges = [0, n // 4, n // 2, 3 * n // 4, n]
    return [rows_sorted[edges[i]:edges[i + 1]] for i in range(4)]


def mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else float("nan")


def analyze_msmarco() -> None:
    with open("results/oracle_experiment.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    print(f"\n=== MS MARCO dev (n={len(rows)}) ===")
    print(f"{'Quartile':<10} {'n':>4} {'OrigNDCG':>9} {'OracleGain':>11} {'UncondGain':>11} {'%Helpful':>9}")
    for qi, bucket in enumerate(quartiles(rows, "orig_ndcg10"), 1):
        orig = mean([float(r["orig_ndcg10"]) for r in bucket])
        oracle_gain = mean([float(r["oracle_ndcg10"]) - float(r["orig_ndcg10"]) for r in bucket])
        uncond_gain = mean([float(r["unconditional_ndcg10"]) - float(r["orig_ndcg10"]) for r in bucket])
        helpful = []
        for r in bucket:
            cndcgs = json.loads(r["candidate_ndcgs"])
            o = float(r["orig_ndcg10"])
            helpful.extend([1 if c > o + 1e-6 else 0 for c in cndcgs])
        pct_helpful = 100 * mean(helpful)
        print(f"Q{qi:<9} {len(bucket):>4} {orig:>9.4f} {oracle_gain:>+11.4f} {uncond_gain:>+11.4f} {pct_helpful:>8.1f}%")


def analyze_held_out(name: str, path: str) -> None:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    print(f"\n=== {name} (n={len(rows)}) ===")
    print(f"{'Quartile':<10} {'n':>4} {'OrigNDCG':>9} {'OracleGain':>11} {'UncondGain':>11} {'SelGain':>9}")
    for qi, bucket in enumerate(quartiles(rows, "orig_ndcg10"), 1):
        orig = mean([float(r["orig_ndcg10"]) for r in bucket])
        oracle_gain = mean([float(r["oracle_ndcg10"]) - float(r["orig_ndcg10"]) for r in bucket])
        uncond_gain = mean([float(r["all8_rrf_ndcg10"]) - float(r["orig_ndcg10"]) for r in bucket])
        sel_gain = mean([float(r["selector_ndcg10"]) - float(r["orig_ndcg10"]) for r in bucket])
        print(f"Q{qi:<9} {len(bucket):>4} {orig:>9.4f} {oracle_gain:>+11.4f} {uncond_gain:>+11.4f} {sel_gain:>+9.4f}")


if __name__ == "__main__":
    analyze_msmarco()
    analyze_held_out("TREC DL 2019+2020", "results/trecdl_main_results.csv")
    analyze_held_out("FiQA-2018", "results/fiqa_main_results.csv")
