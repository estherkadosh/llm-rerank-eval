# Two-stage retrieval: BM25 + LLM re-ranking (Hebrew)

Search over Hebrew customer-support complaints in two stages: a fast lexical
retriever picks candidates, an LLM re-ranks them, and both stages are measured
against a hand-labelled gold set.

I designed and built this exercise for the LLM module I teach at the Hebrew
University Hi-Tech Academy: the corpus, the gold set, the pipeline, the two
Streamlit demos and the evaluation.

## Problem

Keyword search on Hebrew text fails on word order and on phrases that are split
across words. A cheap retriever can put the right complaint somewhere in the top
ten, but the customer sees only the top five. The question this project answers
is narrow and measurable: how much does an LLM re-ranking stage improve
Recall@5 and MRR@5 over BM25 alone, and does the number of candidates matter?

## Pipeline

1. **Tokenise** — lowercase, keep Hebrew (`\u0590-\u05FF`), Latin and digits,
   drop everything else. Optional word bigrams (`מילת_מילה`) for phrase matching.
2. **Stage 1 — BM25** (`rank_bm25`, k1=1.5, b=0.75) ranks all 21 complaints and
   returns the top N candidates.
3. **Stage 2 — LLM re-rank** sends the query and the N candidates to the model,
   which returns a JSON list of complaint IDs in relevance order. The reply is
   validated: only integer IDs that are real candidates are accepted. On an
   error or a rate limit the order falls back to BM25, and the fallback is
   counted, so a degraded run cannot be mistaken for a good one.
4. **Measure** Recall@5 and MRR@5 for the BM25 order and for the re-ranked order,
   at N = 5, 10 and 15 candidates.

## Results

From `output/comparison_table.csv`, a single run on 2026-10-11 with 10 labelled
queries:

| Candidates | Recall@5 BM25 | Recall@5 re-rank | MRR@5 BM25 | MRR@5 re-rank |
|---:|---:|---:|---:|---:|
| 5 | 0.783 | 0.783 | 0.767 | 1.000 |
| 10 | 0.783 | 0.900 | 0.767 | 1.000 |
| 15 | 0.783 | 1.000 | 0.767 | 1.000 |

Two things the table shows:

- Re-ranking does not change Recall@5 at 5 candidates, because the same five
  items come back in a different order. Only the order, and therefore MRR,
  can move. Recall improves only once stage 1 brings back more candidates than
  the five that will be shown.
- With 15 candidates the re-ranked list puts every relevant complaint in the top
  five (Recall@5 = 1.0) and moves the first relevant one to rank 1 for every
  query (MRR@5 = 1.0), against 0.767 for BM25 alone.

The `status` column in the CSV marks these numbers as a historical run that was
not re-validated against the current data files.

## Files

| File | Role |
|---|---|
| `shared_pipeline.py` | Data loading, tokenisation, BM25, metrics, LLM client and reply parsing. |
| `rerank_analysis.py` | The full experiment: 3 candidate settings x 10 queries, writes `output/comparison_table.csv`. |
| `eval_app.py` | Streamlit view of the gold set: per-query Recall@5 and MRR@5, and which relevant complaint was missed. |
| `rerank_app.py` | Streamlit view of one evaluation run: BM25 order next to the re-ranked order, with metric deltas. |
| `data/complaints.json` | 21 complaints with IDs. |
| `data/eval_queries.json` | The gold set: query plus the IDs that a person marked as relevant. |
| `output/comparison_table.csv` | Saved results of the run above. |
| `safe_errors.py` | Turns SDK exceptions into short messages without leaking response bodies. |

## Run

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=...        # only the re-ranking stage needs it

python rerank_analysis.py        # ~30 model calls, writes output/comparison_table.csv
streamlit run eval_app.py        # metrics, no API key needed
streamlit run rerank_app.py      # before/after comparison, needs the key
```

`rerank_analysis.py` sleeps between calls to stay under 60 requests per minute
and retries once on HTTP 429. If any query falls back to the BM25 order, the run
prints a warning and does not pick a "best configuration".

## Limitations

- 21 documents and 10 queries. That is enough to see the shape of the effect and
  far too little to claim a general result; no significance test is possible here.
- Relevance labels come from a single annotator, me, in one pass. A second
  annotator would be needed to measure label noise.
- One model, one provider, one run. Temperature is 0 but the numbers were not
  reproduced across runs or models.
- The re-ranker can only reorder what stage 1 retrieved. A relevant complaint
  outside the candidate set is unreachable, which is why Recall@5 stays flat at
  5 candidates.
