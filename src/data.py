"""Queries/qrels loading for MS MARCO/TREC-DL (via ir_datasets) and FiQA-2018
(BEIR format). Deliberately does NOT load the full corpus into memory --
8.8M docs is too much to hold as a Python dict; corpus text access goes
through the BM25 SQLite index (src/bm25_index.py) instead, which already
stores it.
"""
from __future__ import annotations

import csv
import json
import os

import ir_datasets

from src.config import CONFIG

Queries = dict[str, str]
Qrels = dict[str, dict[str, int]]


def load_queries_qrels(dataset_name: str | None = None) -> tuple[Queries, Qrels]:
    """For MS MARCO/TREC-DL datasets (dataset_name like
    'msmarco-passage/trec-dl-2019/judged'). Small (tens to thousands of
    queries), fine to hold in memory.
    """
    name = dataset_name or CONFIG.dataset
    ds = ir_datasets.load(name)

    queries: Queries = {q.query_id: q.text for q in ds.queries_iter()}
    qrels: Qrels = {}
    for qrel in ds.qrels_iter():
        qrels.setdefault(qrel.query_id, {})[qrel.doc_id] = qrel.relevance

    return queries, qrels


def corpus_dataset_name(dataset_name: str | None = None) -> str:
    """The underlying corpus dataset name for a given queries/qrels dataset
    -- TREC DL 2019 and 2020 both sit on top of the same 'msmarco-passage'
    corpus, so the BM25 index only needs building once for both.
    """
    name = dataset_name or CONFIG.dataset
    return name.split("/")[0]


def load_fiqa(split: str = "test") -> tuple[dict[str, dict[str, str]], Queries, Qrels]:
    """BEIR-format FiQA-2018: small enough (57K docs, 648 test queries) to
    load the corpus into memory directly, unlike MS MARCO.
    """
    base = os.path.join(CONFIG.data_dir, "fiqa")

    corpus: dict[str, dict[str, str]] = {}
    with open(os.path.join(base, "corpus.jsonl")) as f:
        for line in f:
            row = json.loads(line)
            corpus[row["_id"]] = {"title": row.get("title", ""), "text": row.get("text", "")}

    queries: Queries = {}
    with open(os.path.join(base, "queries.jsonl")) as f:
        for line in f:
            row = json.loads(line)
            queries[row["_id"]] = row["text"]

    qrels: Qrels = {}
    with open(os.path.join(base, "qrels", f"{split}.tsv")) as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # header: query-id  corpus-id  score
        for qid, doc_id, score in reader:
            qrels.setdefault(qid, {})[doc_id] = int(score)

    return corpus, queries, qrels
