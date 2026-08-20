"""BM25 retrieval via SQLite FTS5 -- no JVM, disk-backed, scales to the
full 8.8M-passage MS MARCO corpus (see project history: rank_bm25's
in-memory index needed ~38GB RAM extrapolated vs. 16GB available;
Pyserini/Lucene hit a native JVM crash on this machine's JDK).
"""
from __future__ import annotations

import json
import sqlite3
import time

import ir_datasets

Hit = tuple[str, float]


def build_index(corpus_dataset_name: str, db_path: str, batch_size: int = 50_000) -> None:
    ds = ir_datasets.load(corpus_dataset_name)

    con = sqlite3.connect(db_path)
    con.execute("PRAGMA synchronous=OFF")
    con.execute("PRAGMA journal_mode=MEMORY")
    con.execute("DROP TABLE IF EXISTS docs")
    con.execute("CREATE VIRTUAL TABLE docs USING fts5(doc_id UNINDEXED, text)")

    batch = []
    n = 0
    t0 = time.time()
    for doc in ds.docs_iter():
        batch.append((doc.doc_id, doc.text))
        if len(batch) >= batch_size:
            con.executemany("INSERT INTO docs(doc_id, text) VALUES (?, ?)", batch)
            con.commit()
            n += len(batch)
            batch = []
            elapsed = time.time() - t0
            print(f"[bm25_index] {n} docs indexed in {elapsed:.1f}s ({n/elapsed:.0f} docs/s)", flush=True)
    if batch:
        con.executemany("INSERT INTO docs(doc_id, text) VALUES (?, ?)", batch)
        con.commit()
        n += len(batch)

    print(f"[bm25_index] done: {n} docs indexed in {time.time()-t0:.1f}s -> {db_path}", flush=True)
    con.close()


def build_index_from_jsonl(corpus_path: str, db_path: str, batch_size: int = 50_000) -> None:
    """For local BEIR-format corpora (title + text fields) too small to
    warrant ir_datasets, e.g. FiQA-2018 (57K docs).
    """
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA synchronous=OFF")
    con.execute("PRAGMA journal_mode=MEMORY")
    con.execute("DROP TABLE IF EXISTS docs")
    con.execute("CREATE VIRTUAL TABLE docs USING fts5(doc_id UNINDEXED, text)")

    batch = []
    n = 0
    t0 = time.time()
    with open(corpus_path) as f:
        for line in f:
            row = json.loads(line)
            text = f"{row.get('title', '')} {row.get('text', '')}".strip()
            batch.append((row["_id"], text))
            if len(batch) >= batch_size:
                con.executemany("INSERT INTO docs(doc_id, text) VALUES (?, ?)", batch)
                con.commit()
                n += len(batch)
                batch = []
    if batch:
        con.executemany("INSERT INTO docs(doc_id, text) VALUES (?, ?)", batch)
        con.commit()
        n += len(batch)

    print(f"[bm25_index] done: {n} docs indexed in {time.time()-t0:.1f}s -> {db_path}", flush=True)
    con.close()


class BM25Index:
    def __init__(self, db_path: str):
        self.con = sqlite3.connect(db_path)

    def search(self, query_text: str, k: int = 100) -> list[Hit]:
        # FTS5's bm25() returns lower-is-better (negated internally); flip
        # sign so this matches the rest of the pipeline's higher-is-better
        # convention (pytrec_eval, cosine similarity, etc.).
        safe_query = _escape_fts5_query(query_text)
        rows = self.con.execute(
            "SELECT doc_id, -bm25(docs) AS score FROM docs WHERE docs MATCH ? "
            "ORDER BY score DESC LIMIT ?",
            (safe_query, k),
        ).fetchall()
        return [(doc_id, score) for doc_id, score in rows]

    def get_text(self, doc_id: str) -> str | None:
        row = self.con.execute("SELECT text FROM docs WHERE doc_id = ?", (doc_id,)).fetchone()
        return row[0] if row else None

    def close(self) -> None:
        self.con.close()


def _escape_fts5_query(text: str) -> str:
    """FTS5 query syntax treats -, ", *, (, ) etc. as operators; wrap each
    token in double quotes so arbitrary query/passage text is matched as
    plain terms (OR'd together, FTS5's default) rather than parsed as a
    query expression that can raise a syntax error on real user queries.
    """
    tokens = text.split()
    escaped = [f'"{t.replace(chr(34), "")}"' for t in tokens if t]
    return " OR ".join(escaped) if escaped else '""'
