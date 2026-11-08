"""Camera-ready analysis (cached results only, no LLM calls or retrieval). Usage: python -m src.heldout_power_analysis [repo_root]"""
import sys, csv, numpy as np
from scipy.stats import wilcoxon
root = sys.argv[1] if len(sys.argv) > 1 else "."; rng = np.random.default_rng(0)
def boot(d, B=10000):
    idx = rng.integers(0, len(d), (B, len(d))); m = d[idx].mean(1); return np.percentile(m, [2.5, 97.5])
def report(name, rows, col):
    o = np.array([float(r["orig_ndcg10"]) for r in rows]); s = np.array([float(r[col]) for r in rows])
    d = s - o; lo, hi = boot(d); w = (d > 1e-9).sum(); l = (d < -1e-9).sum(); t = len(d) - w - l
    p = wilcoxon(d[np.abs(d) > 1e-9]).pvalue if w + l > 5 else float("nan")
    mde = 2.8 * d.std(ddof=1) / np.sqrt(len(d))  # 80% power, alpha .05 two-sided
    print(f"{name:28s} n={len(d):3d} mean {d.mean():+.4f} CI[{lo:+.4f},{hi:+.4f}] W/T/L {w}/{t}/{l} wilcoxon p={p:.3f} MDE80={mde:.4f} sd={d.std(ddof=1):.3f}")
    return d
tr = list(csv.DictReader(open(f"{root}/results/trecdl_main_results.csv")))
fq = list(csv.DictReader(open(f"{root}/results/fiqa_main_results.csv")))
for col, lab in [("selector_ndcg10", "selector"), ("all8_rrf_ndcg10", "uncond"), ("oracle_ndcg10", "oracle")]:
    report(f"TREC DL {lab}", tr, col)
    for y in ("2019", "2020"): report(f"  TREC DL {y} {lab}", [r for r in tr if r["year"] == y], col)
    report(f"FiQA {lab}", fq, col)
# n needed for FiQA selector CI to exclude zero at observed effect
d = np.array([float(r["selector_ndcg10"]) - float(r["orig_ndcg10"]) for r in fq])
print(f"FiQA selector: n needed for 80% power at observed mean = {(2.8*d.std(ddof=1)/d.mean())**2:.0f}")
d = np.array([float(r["selector_ndcg10"]) - float(r["orig_ndcg10"]) for r in tr])
print(f"TREC selector: n needed for 80% power at observed mean = {(2.8*d.std(ddof=1)/d.mean())**2:.0f}")
print("TREC DL accepted-any rate", np.mean([int(r["n_accepted"])>0 for r in tr]), "FiQA", np.mean([int(r["n_accepted"])>0 for r in fq]))
