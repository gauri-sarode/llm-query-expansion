"""Dense (E5-base-v2) retrieval for FiQA -- robustness check for whether
the selection gap (Section 7) is a lexical-retrieval-specific phenomenon.
FiQA is small enough (57,638 docs) to embed and hold in memory as a plain
numpy matrix; no FAISS/ANN index needed for a one-off research evaluation.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import CONFIG

Hit = tuple[str, float]


def build_dense_index(corpus_path: str, out_path: str, batch_size: int = 64,
                       chunk_size: int = 2000) -> None:
    ckpt_path = out_path + ".ckpt.npz"
    model = SentenceTransformer(CONFIG.dual_encoder_model, device="mps")
    print("[dense_index] model loaded", flush=True)

    doc_ids, texts = [], []
    with open(corpus_path) as f:
        for line in f:
            row = json.loads(line)
            text = f"{row.get('title', '')} {row.get('text', '')}".strip()
            doc_ids.append(row["_id"])
            texts.append(CONFIG.dual_encoder_doc_prefix + text)
    print(f"[dense_index] {len(texts)} docs loaded from corpus", flush=True)

    all_embs = []
    start = 0
    if os.path.exists(ckpt_path):
        ckpt = np.load(ckpt_path)
        all_embs = [ckpt["embs"]]
        start = int(ckpt["next_i"])
        print(f"[dense_index] resuming from checkpoint: {start}/{len(texts)} already encoded", flush=True)

    t0 = time.time()
    for chunk_start in range(start, len(texts), chunk_size):
        chunk = texts[chunk_start:chunk_start + chunk_size]
        embs = model.encode(chunk, batch_size=batch_size, show_progress_bar=False,
                             normalize_embeddings=True, convert_to_numpy=True)
        all_embs.append(embs)
        done = chunk_start + len(chunk)
        elapsed = time.time() - t0
        rate = (done - start) / elapsed if elapsed > 0 else 0
        eta_s = (len(texts) - done) / rate if rate > 0 else float("nan")
        print(f"[dense_index] {done}/{len(texts)} encoded, {elapsed:.0f}s elapsed, "
              f"{rate:.1f} docs/s, ETA {eta_s/60:.1f}min", flush=True)
        np.savez(ckpt_path, embs=np.concatenate(all_embs), next_i=done)

    final_embs = np.concatenate(all_embs).astype(np.float32)
    print(f"[dense_index] {len(texts)} docs encoded in {time.time()-t0:.1f}s -> {out_path}", flush=True)
    np.savez(out_path, doc_ids=np.array(doc_ids), embs=final_embs)
    os.remove(ckpt_path)


class DenseIndex:
    def __init__(self, index_path: str, corpus_path: str | None = None):
        data = np.load(index_path, allow_pickle=True)
        self.doc_ids = data["doc_ids"]
        self.embs = data["embs"]  # (N, D), already L2-normalized
        self.model = SentenceTransformer(CONFIG.dual_encoder_model, device="mps")
        self.texts: dict[str, str] = {}
        if corpus_path:
            with open(corpus_path) as f:
                for line in f:
                    row = json.loads(line)
                    self.texts[row["_id"]] = f"{row.get('title', '')} {row.get('text', '')}".strip()

    def search(self, query_text: str, k: int = 100) -> list[Hit]:
        q = self.model.encode([CONFIG.dual_encoder_query_prefix + query_text],
                               normalize_embeddings=True, convert_to_numpy=True)[0]
        scores = self.embs @ q  # cosine similarity (both normalized)
        top_idx = np.argpartition(-scores, k)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [(str(self.doc_ids[i]), float(scores[i])) for i in top_idx]

    def get_text(self, doc_id: str) -> str | None:
        return self.texts.get(doc_id)


if __name__ == "__main__":
    build_dense_index("data/fiqa/corpus.jsonl", "data/fiqa_dense_index.npz")
