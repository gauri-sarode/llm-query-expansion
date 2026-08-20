"""Best-of-k oracle headroom curve (k=1,2,4,8) from already-collected MS
MARCO candidate NDCGs -- tests whether the best-of-8 oracle headroom
result is a real property of candidate diversity or just a mechanical
consequence of taking a max over more candidates. For each k, an
unbiased estimate is the mean, over many random k-subsets of the 8
candidates (order-agnostic, no bias toward naive-first or grounded-first
ordering), of the max NDCG within that subset. No new LLM calls or
retrieval.
"""
from __future__ import annotations

import csv
import json
import random

N_RESAMPLES = 200
KS = [1, 2, 4, 8]


def best_of_k(candidate_ndcgs: list[float], k: int, rng: random.Random) -> float:
    if k >= len(candidate_ndcgs):
        return max(candidate_ndcgs)
    draws = [max(rng.sample(candidate_ndcgs, k)) for _ in range(N_RESAMPLES)]
    return sum(draws) / len(draws)


def main() -> None:
    rng = random.Random(42)
    with open("results/oracle_experiment.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    orig_mean = sum(float(r["orig_ndcg10"]) for r in rows) / len(rows)
    print(f"n={len(rows)}")
    print(f"Original: {orig_mean:.4f}\n")
    print(f"{'k':>3} {'Best-of-k oracle':>18} {'Headroom (rel.)':>16}")
    for k in KS:
        per_query = [best_of_k(json.loads(r["candidate_ndcgs"]), k, rng) for r in rows]
        mean_k = sum(per_query) / len(per_query)
        headroom = 100 * (mean_k - orig_mean) / orig_mean
        print(f"{k:>3} {mean_k:>18.4f} {headroom:>+15.1f}%")


if __name__ == "__main__":
    main()
