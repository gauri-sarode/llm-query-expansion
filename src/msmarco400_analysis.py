"""One-off analysis of the scaled-up n=400 MS MARCO oracle_experiment.csv:
naive-vs-grounded ablation, paired bootstrap 95% CIs, and the baseline-NDCG
vs. oracle-gain Spearman correlation used in the paper's structural-shift
discussion. No new LLM calls or retrieval -- pure post-hoc stats on the
already-collected CSV.
"""
from __future__ import annotations

import csv
import json
import random

N_BOOT = 10_000


def spearman(xs: list[float], ys: list[float]) -> float:
    def rank(vals: list[float]) -> list[float]:
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        ranks = [0.0] * len(vals)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg_rank = (i + j) / 2.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg_rank
            i = j + 1
        return ranks

    rx, ry = rank(xs), rank(ys)
    n = len(xs)
    mean_rx, mean_ry = sum(rx) / n, sum(ry) / n
    cov = sum((a - mean_rx) * (b - mean_ry) for a, b in zip(rx, ry))
    var_x = sum((a - mean_rx) ** 2 for a in rx)
    var_y = sum((b - mean_ry) ** 2 for b in ry)
    return cov / (var_x * var_y) ** 0.5


def bootstrap_ci(deltas: list[float], n_boot: int = N_BOOT, seed: int = 42) -> tuple[float, float, float]:
    rng = random.Random(seed)
    n = len(deltas)
    mean = sum(deltas) / n
    boot_means = []
    for _ in range(n_boot):
        sample = [deltas[rng.randrange(n)] for _ in range(n)]
        boot_means.append(sum(sample) / n)
    boot_means.sort()
    lo = boot_means[int(0.025 * n_boot)]
    hi = boot_means[int(0.975 * n_boot)]
    return mean, lo, hi


def main() -> None:
    with open("results/oracle_experiment.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    print(f"n={n}")

    orig = [float(r["orig_ndcg10"]) for r in rows]
    uncond = [float(r["unconditional_ndcg10"]) for r in rows]
    oracle = [float(r["oracle_ndcg10"]) for r in rows]

    print(f"\nOriginal:      {sum(orig)/n:.4f}")
    print(f"Unconditional: {sum(uncond)/n:.4f}")
    print(f"Oracle:        {sum(oracle)/n:.4f}")
    print(f"Relative headroom: {100*(sum(oracle)/n - sum(orig)/n)/(sum(orig)/n):.1f}%")

    # --- naive vs grounded ablation ---
    naive_ndcgs, grounded_ndcgs = [], []
    naive_best4, grounded_best4 = [], []
    for r in rows:
        cndcgs = json.loads(r["candidate_ndcgs"])
        naive4, grounded4 = cndcgs[:4], cndcgs[4:]
        naive_ndcgs.extend(naive4)
        grounded_ndcgs.extend(grounded4)
        naive_best4.append(max(naive4))
        grounded_best4.append(max(grounded4))

    print(f"\n=== Naive vs grounded (n={n}) ===")
    print(f"Naive mean per-candidate NDCG@10:    {sum(naive_ndcgs)/len(naive_ndcgs):.4f}")
    print(f"Grounded mean per-candidate NDCG@10: {sum(grounded_ndcgs)/len(grounded_ndcgs):.4f}")
    print(f"Naive best-of-4:    {sum(naive_best4)/n:.4f}")
    print(f"Grounded best-of-4: {sum(grounded_best4)/n:.4f}")

    # --- bootstrap CIs ---
    oracle_delta = [o - g for o, g in zip(oracle, orig)]
    uncond_delta = [u - g for u, g in zip(uncond, orig)]
    print(f"\n=== Paired bootstrap 95% CI ({N_BOOT} resamples) ===")
    m, lo, hi = bootstrap_ci(oracle_delta)
    print(f"Oracle - Original:        {m:+.4f}  CI [{lo:+.4f}, {hi:+.4f}]")
    m, lo, hi = bootstrap_ci(uncond_delta)
    print(f"Unconditional - Original: {m:+.4f}  CI [{lo:+.4f}, {hi:+.4f}]")

    # --- Spearman: baseline NDCG vs oracle gain ---
    gain = [o - g for o, g in zip(oracle, orig)]
    rho = spearman(orig, gain)
    print(f"\nSpearman(original NDCG@10, oracle gain), n={n}: {rho:+.4f}")


if __name__ == "__main__":
    main()
