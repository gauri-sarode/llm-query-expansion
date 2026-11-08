# Not Every Expansion Helps: The Selection and Generalization Gap in LLM Query Expansion

Code and experiment logs for a paper studying whether LLM-generated query
expansions can be selectively applied to retrieval based on their
predicted counterfactual utility, rather than applied unconditionally or
not at all.

Best-of-8 oracle selection among LLM-generated candidate expansions
significantly outperforms the original query on MS MARCO dev, TREC DL
2019/2020, and FiQA-2018. Unconditional (unselected) expansion, by
contrast, is unreliable and net-harmful as a point estimate on all three.
A lightweight retrieval-state utility selector (logistic regression on six
features, no retriever fine-tuning or reinforcement learning) ranks
candidates better than a published gating baseline (AUROC 0.69 vs. 0.59),
but in-distribution it recovers about a third of the headroom only when
ground truth breaks ties among the candidates it accepts; acting on its
own top prediction it does not beat the original query, and more
expressive or calibrated selectors do not close this gap. Held out, it
transfers unevenly -- positive on FiQA, negative on TREC DL.
Quartile stratification by baseline retrieval strength, plus a robustness
check under dense retrieval and a second LLM generator, characterize when
and why the selection gap persists.

## Datasets

- **Primary**: MS MARCO Passage Ranking (dev) + TREC DL 2019/2020 (deep,
  graded final evaluation) -- ~8.8M passages, accessed via `ir_datasets`.
- **Cross-domain**: FiQA-2018 (BEIR) -- naive rewriting is documented to
  hurt retrieval here, making it a stress test rather than an
  expansion-friendly benchmark.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in HF_API_TOKEN/ANTHROPIC_API_KEY if not using Ollama
```

BM25 is SQLite FTS5 (Python standard library, no JVM). Dense retrieval
(FiQA robustness check only) uses E5-base-v2 via `sentence-transformers`
on Apple MPS.

## Repo layout

```
src/
  config.py                    -- all run knobs (dataset, seed, model names, k values)
  llm_client.py                -- provider-agnostic LLM client (ollama / huggingface / anthropic)
  metrics.py                   -- NDCG@K / Recall@K / MRR via pytrec_eval
  data.py                      -- query/qrel loading (ir_datasets, BEIR-format FiQA)
  bm25_index.py                -- SQLite FTS5 BM25 index build + search
  dense_index.py                -- E5-base-v2 dense index build + search (FiQA robustness check)
  expand.py                    -- naive / retrieval-grounded candidate generation
  prf_baseline.py / prf_eval.py -- classical (non-LLM) pseudo-relevance-feedback control
  oracle_experiment.py         -- main MS MARCO oracle/unconditional/naive-vs-grounded run
  selector_experiment.py       -- selector training + 5-fold CV
  trecdl_eval.py / fiqa_eval.py -- held-out selector evaluation on TREC DL / FiQA
  finding3_fiqa.py             -- dense-retrieval + second-generator robustness check
  stratified_analysis.py / selector_quartile_msmarco.py -- quartile-stratification analysis
  bestofk_analysis.py          -- best-of-k oracle headroom curve
  calibration_diagnostic.py    -- selector predicted-probability distribution shift check
  selector_family_analysis.py  -- LR vs calibrated LR / GBDT / random forest / MLP selectors,
                                  upper-bound vs deployable headroom recovery (paper Table 7)
  heldout_power_analysis.py    -- held-out bootstrap CIs, win/tie/loss, per-year splits,
                                  minimum detectable effects (paper Section 7.5)

results/  -- per-experiment CSVs (oracle_experiment.csv is the main MS MARCO run;
             trecdl_main_results.csv / fiqa_main_results.csv are held-out selector runs;
             finding3_fiqa_*.csv are the dense-retrieval/second-generator robustness runs)
```

The two camera-ready analyses read only cached files in `results/` (no
LLM calls, no index needed):

```bash
python -m src.selector_family_analysis
python -m src.heldout_power_analysis
```

`data/` (BM25/dense indexes, raw corpora) is gitignored -- rebuild via
`bm25_index.py`/`dense_index.py`, or fetch through `ir_datasets` and the
BEIR FiQA download.
