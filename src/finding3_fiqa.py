"""Finding 3 robustness check: does the selection gap (oracle headroom vs.
unreliable unconditional expansion) persist under (a) dense retrieval
instead of BM25, and (b) an alternate LLM generator instead of phi4-mini?
Both conditions share the same FiQA query sample and dense index, varying
only the generator, for a clean isolated comparison. Incremental writes +
resume, per this project's established crash-safety pattern.
"""
from __future__ import annotations

import argparse
import csv
import os
import random

from src.config import CONFIG
from src.data import load_fiqa
from src.dense_index import DenseIndex
from src.expand import generate_grounded_candidates, generate_naive_candidates
from src.metrics import evaluate_per_query
from src.oracle_experiment import rrf_fuse, HARM_EPS

N_SAMPLE = 40


def run_condition(generator: str, qids: list[str], queries: dict, qrels: dict,
                   idx: DenseIndex, out_path: str) -> None:
    object.__setattr__(CONFIG, "expansion_model", generator)
    fieldnames = ["qid", "orig_ndcg10", "unconditional_ndcg10", "oracle_ndcg10", "outcome"]
    write_header = not os.path.exists(out_path)
    already_done = set()
    if not write_header:
        with open(out_path, newline="") as f:
            already_done = {r["qid"] for r in csv.DictReader(f)}
        print(f"[{generator}] Resuming: {len(already_done)} already done.", flush=True)
    out_f = open(out_path, "a", newline="")
    writer = csv.DictWriter(out_f, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()
        out_f.flush()

    for i, qid in enumerate(qids):
        if qid in already_done:
            continue
        qtext = queries[qid]
        rel_docs = {qid: qrels[qid]}

        orig_hits = idx.search(qtext, k=100)
        orig_ndcg = evaluate_per_query(rel_docs, {qid: {d: s for d, s in orig_hits}}, (10,))[qid]["ndcg_cut_10"]
        context = [idx.get_text(d) or "" for d, _ in orig_hits[:3]]

        try:
            naive = generate_naive_candidates(qtext)
            grounded = generate_grounded_candidates(qtext, context)
        except Exception as exc:  # noqa: BLE001
            print(f"[{generator}] qid={qid} generation FAILED: {exc}", flush=True)
            naive = [qtext] * CONFIG.n_expansion_candidates
            grounded = [qtext] * CONFIG.n_expansion_candidates

        all_candidates = naive + grounded
        candidate_hits = [idx.search(c, k=100) for c in all_candidates]
        candidate_ndcgs = [
            evaluate_per_query(rel_docs, {qid: {d: s for d, s in hits}}, (10,))[qid]["ndcg_cut_10"]
            for hits in candidate_hits
        ]
        uncond_run = {qid: rrf_fuse([orig_hits] + candidate_hits, top_k=100)}
        uncond_ndcg = evaluate_per_query(rel_docs, uncond_run, (10,))[qid]["ndcg_cut_10"]
        oracle_ndcg = max(candidate_ndcgs)
        delta = oracle_ndcg - orig_ndcg
        outcome = "helped" if delta > HARM_EPS else ("harmed" if delta < -HARM_EPS else "unchanged")

        writer.writerow({"qid": qid, "orig_ndcg10": orig_ndcg, "unconditional_ndcg10": uncond_ndcg,
                          "oracle_ndcg10": oracle_ndcg, "outcome": outcome})
        out_f.flush()
        os.fsync(out_f.fileno())
        if (i + 1) % 5 == 0:
            print(f"[{generator}] {i+1}/{len(qids)} done", flush=True)

    out_f.close()

    with open(out_path, newline="") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    orig = sum(float(r["orig_ndcg10"]) for r in rows) / n
    uncond = sum(float(r["unconditional_ndcg10"]) for r in rows) / n
    oracle = sum(float(r["oracle_ndcg10"]) for r in rows) / n
    print(f"\n=== {generator} + dense retrieval, FiQA (n={n}) ===")
    print(f"Original:      {orig:.4f}")
    print(f"Unconditional: {uncond:.4f}")
    print(f"Oracle:        {oracle:.4f}")
    print(f"Relative headroom: {100*(oracle-orig)/orig:+.1f}%")
    print(f"Unconditional recovery: {100*(uncond-orig)/(oracle-orig):+.1f}%")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generator", choices=["phi4-mini", "qwen2.5:3b"], required=True)
    args = parser.parse_args()

    idx = DenseIndex("data/fiqa_dense_index.npz", corpus_path="data/fiqa/corpus.jsonl")
    _corpus, queries, qrels = load_fiqa("test")
    judged_qids = sorted([qid for qid in queries if qid in qrels])
    sample_qids = random.Random(CONFIG.seed).sample(judged_qids, k=min(N_SAMPLE, len(judged_qids)))

    out_path = f"results/finding3_fiqa_{args.generator.replace(':', '_').replace('.', '')}.csv"
    run_condition(args.generator, sample_qids, queries, qrels, idx, out_path)


if __name__ == "__main__":
    main()
