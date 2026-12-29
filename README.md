# Two-stage retrieval: BM25 + LLM re-ranking (Hebrew)

[![ci](https://github.com/estherkadosh/llm-rerank-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/estherkadosh/llm-rerank-eval/actions/workflows/ci.yml)

Search over Hebrew customer-support complaints in two stages: a fast lexical
retriever picks candidates, an LLM re-ranks them, and both stages are measured
against a hand-labelled gold set.

I designed and built this exercise for the LLM module I teach at the Hebrew
University Hi-Tech Academy: the corpus, the gold set, the pipeline, the two
Streamlit demos and the evaluation.

## Problem

Keyword search on Hebrew text fails on word order and on phrases that are split
across words. A cheap retriever can put the right complaint somewhere in the top
ten, but the customer sees only the top five. The question is narrow and
measurable: how much does an LLM re-ranking stage improve Recall@5 and MRR@5
over BM25 alone, and does the number of candidates matter?

## Pipeline

```mermaid
flowchart LR
  Q[Query] --> T[Tokenise] --> B[BM25 ranks 21 complaints]
  B -->|top N = 5, 10, 15| R[LLM re-rank]
  R --> V{Valid JSON list of candidate IDs?}
  V -->|yes| M[Recall@5, MRR@5]
  V -->|no| F[Keep BM25 order, count a fallback] --> M
```

1. **Tokenise**: lowercase, keep Hebrew, Latin and digits. Optional bigrams.
2. **Stage 1, BM25** (`rank_bm25`, k1=1.5, b=0.75) ranks all 21 complaints.
3. **Stage 2, LLM re-rank** gets the query and N candidates, returns a JSON list
   of IDs. Only integer IDs that are real candidates are accepted. A failed or
   short reply is filled from the BM25 order and counted, so a degraded run
   cannot be mistaken for a good one.
4. **Measure** both orders at N = 5, 10 and 15.

## Run

```bash
pip install -r requirements.txt
python rerank_analysis.py --bm25-only   # baseline, no API key
export OPENAI_API_KEY=...
python rerank_analysis.py               # every number below, about 90 model calls
streamlit run eval_app.py               # metrics per query, no API key
streamlit run rerank_app.py             # before and after, needs the key
```

The analysis writes `output/comparison_table.csv` and `output/rankings.json`
(every ranking of every run). Tests: `pip install -r requirements-dev.txt`, then
`pytest`. One test recomputes the table from the saved rankings.

## Results

![Recall@5 grows with the candidate pool](docs/results.svg)

2026-12-15, `gpt-6-luna`, temperature 0, 10 queries, 21 documents, 3 runs per
setting, 90 model calls, 0 fallbacks. All three runs gave the same scores.

| Candidates N | Recall@5 BM25 | Best possible Recall@5 at N | Recall@5 re-rank | MRR@5 BM25 | MRR@5 re-rank |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.783 | 0.783 | 0.783 | 0.767 | 1.000 |
| 10 | 0.783 | 0.900 | 0.900 | 0.767 | 1.000 |
| 15 | 0.783 | 1.000 | 1.000 | 0.767 | 1.000 |

BM25 with bigrams, no model: Recall@5 0.783, MRR@5 0.833.

- The re-ranker reached the ceiling at every N. What limits Recall@5 here is how
  many relevant complaints stage 1 hands over, not the order the model picks.
- At N = 5 recall cannot move: the same five items come back in another order.
- An earlier run on 2026-10-11 gave the same table.

### How sure, and at what cost

`python uncertainty.py` reads the saved run, makes no model calls, and writes `output/uncertainty.json`: a paired bootstrap
over the 10 queries (10,000 resamples, seed 0) and the tokens of the exact prompts (o200k_base, an estimate).

| Candidates N | Recall@5 gain over BM25, 95% CI | MRR@5 gain, 95% CI | Input tokens per query | USD per 1,000 queries |
|---:|---:|---:|---:|---:|
| 5 | 0.000 [0.000, 0.000] | 0.233 [0.050, 0.417] | 284 | 0.036 |
| 10 | 0.117 [0.000, 0.233] | 0.233 [0.050, 0.417] | 449 | 0.052 |
| 15 | 0.217 [0.083, 0.350] | 0.233 [0.050, 0.417] | 593 | 0.067 |

- With 10 queries the intervals are wide. At N = 10 the recall interval touches zero; at N = 15 it does not.
- The order gain (MRR@5) is the same at every N: the model put a relevant complaint first in every query.
- Cost: price as configured on 2026-12-16, 0.10 / 0.50 USD per million input / output tokens.
  Even at N = 15 the model costs well under a cent per hundred queries, so on this data the price is the candidates' recall, not money.
- The three runs gave the same scores per query, but not always the same order below the relevant items.

## Limitations

- **N = 15 is 71% of the corpus.** With 21 documents the model reads most of the
  collection, so a Recall@5 of 1.000 says little about a real one.
- **Two of the five relevant complaints that BM25 left out of the top five had a
  BM25 score of zero.** They entered the candidates by list order, not by match.
- 21 documents and 10 queries show the shape of the effect. They are far too few
  for a general result, and no significance test is possible.
- One annotator, me, in one pass. Label noise was not measured.
- One model and one provider.

## Files

| File | Role |
|---|---|
| `uncertainty.py` | Paired bootstrap intervals and token cost from the saved run, no model calls. |
| `shared_pipeline.py` | Data loading, tokenisation, BM25, metrics, prompt, reply parsing. |
| `rerank_analysis.py` | The full experiment. Writes `output/`. |
| `eval_app.py` | Streamlit view of the gold set and of what BM25 missed. |
| `rerank_app.py` | Streamlit view of BM25 order next to the re-ranked order. |
| `data/complaints.json` | 21 complaints with IDs. |
| `data/eval_queries.json` | 10 queries with the IDs a person marked as relevant. |
| `safe_errors.py` | Turns SDK exceptions into short messages without response bodies. |

MIT licence.
