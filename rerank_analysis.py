"""Full evaluation: 3 candidate settings x 10 queries x N runs of model calls.

python rerank_analysis.py             3 runs, about 90 model calls
python rerank_analysis.py --runs 1    one run, about 30 model calls
python rerank_analysis.py --bm25-only stage 1 only, no API key
"""
import argparse
import csv
import datetime
import json
import time
from pathlib import Path

from safe_errors import error_status, safe_error
from shared_pipeline import (
    MODEL,
    PROVIDER,
    bm25_ranking,
    build_prompt,
    complete_ranking,
    generate_ranking,
    load_complaints,
    load_eval_queries,
    model_client,
    mrr,
    parse_candidate_ids,
    recall_at_k,
)

# 1- Config
TOP_K = 5
CANDIDATE_SETTINGS = (5, 10, 15)
CALLS_PER_MINUTE = 60
OUTPUT_DIR = Path(__file__).resolve().parent / "output"


# 2- One re-ranking call, with a retry on 429
def llm_rerank(client, query, candidate_ids, doc_by_id, stats, top_k=TOP_K):
    prompt = build_prompt(query, candidate_ids, doc_by_id, top_k)
    numbers = []
    for _ in range(3):
        time.sleep(60 / CALLS_PER_MINUTE)
        stats["model_calls"] += 1
        try:
            numbers = parse_candidate_ids(generate_ranking(client, prompt), candidate_ids)
            break
        except Exception as exc:
            if error_status(exc) == 429 or type(exc).__name__ == "RateLimitError":
                print("  rate limit (429): waiting a minute, then trying again")
                time.sleep(60)
                continue
            print(safe_error(exc))
            break
    ranked, used_fallback = complete_ranking(numbers, candidate_ids, top_k)
    stats["fallback_queries"] += used_fallback
    return ranked


# 3- Metrics
def mean(values):
    values = list(values)
    return sum(values) / len(values)


def score(rankings, gold):
    """Recall@5 and MRR@5 for a list of rankings, in gold-set order."""
    recall = mean(recall_at_k(r[:TOP_K], g["relevant_ids"], TOP_K) for r, g in zip(rankings, gold, strict=True))
    rank = mean(mrr(r[:TOP_K], g["relevant_ids"]) for r, g in zip(rankings, gold, strict=True))
    return recall, rank


def recall_ceiling(orders, gold, candidates):
    """Best Recall@5 any re-ranker could reach with these candidates."""
    return mean(
        min(len(set(o[:candidates]) & set(g["relevant_ids"])), TOP_K) / len(g["relevant_ids"])
        for o, g in zip(orders, gold, strict=True)
    )


# 4- Experiment
def run(runs, bm25_only=False):
    docs, gold = load_complaints(), load_eval_queries()
    doc_by_id = {d["id"]: d["text"] for d in docs}
    orders = [bm25_ranking(g["query"], docs) for g in gold]
    phrase_orders = [bm25_ranking(g["query"], docs, use_bigrams=True) for g in gold]
    base_recall, base_mrr = score(orders, gold)
    phrase_recall, phrase_mrr = score(phrase_orders, gold)
    print(f"{len(docs)} complaints, {len(gold)} queries")
    print(f"BM25            Recall@5={base_recall:.3f} MRR@5={base_mrr:.3f}")
    print(f"BM25 + bigrams  Recall@5={phrase_recall:.3f} MRR@5={phrase_mrr:.3f}")
    if bm25_only:
        return None, None

    client = model_client()
    rows, log = [], []
    for candidates in CANDIDATE_SETTINGS:
        stats = {"model_calls": 0, "fallback_queries": 0}
        scores = []
        for number in range(1, runs + 1):
            after = [
                llm_rerank(client, g["query"], o[:candidates], doc_by_id, stats)
                for g, o in zip(gold, orders, strict=True)
            ]
            scores.append(score(after, gold))
            print(f"N={candidates:2d} run {number}: Recall@5={scores[-1][0]:.3f} MRR@5={scores[-1][1]:.3f}")
            log.append({"candidates": candidates, "run": number, "rankings": after})
        recalls, ranks = [s[0] for s in scores], [s[1] for s in scores]
        rows.append({
            "candidates": candidates,
            "recall@5_bm25": round(base_recall, 3),
            "recall@5_ceiling": round(recall_ceiling(orders, gold, candidates), 3),
            "recall@5_rerank_mean": round(mean(recalls), 3),
            "recall@5_rerank_min": round(min(recalls), 3),
            "recall@5_rerank_max": round(max(recalls), 3),
            "mrr@5_bm25": round(base_mrr, 3),
            "mrr@5_rerank_mean": round(mean(ranks), 3),
            "mrr@5_rerank_min": round(min(ranks), 3),
            "mrr@5_rerank_max": round(max(ranks), 3),
            "provider": PROVIDER, "model": MODEL, "queries": len(gold), "documents": len(docs),
            "runs": runs, "model_calls": stats["model_calls"], "fallbacks": stats["fallback_queries"],
            "date": datetime.date.today().isoformat(),
        })
    record = {
        "date": datetime.date.today().isoformat(), "provider": PROVIDER, "model": MODEL, "top_k": TOP_K,
        "bm25": {"recall@5": round(base_recall, 3), "mrr@5": round(base_mrr, 3)},
        "bm25_bigrams": {"recall@5": round(phrase_recall, 3), "mrr@5": round(phrase_mrr, 3)},
        "queries": [{"query": g["query"], "relevant_ids": g["relevant_ids"], "bm25_order": o}
                    for g, o in zip(gold, orders, strict=True)],
        "rerank": log,
    }
    return rows, record


# 5- Save
def save(rows, record, output_dir=OUTPUT_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "comparison_table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "rankings.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    if any(r["fallbacks"] for r in rows):
        print("WARNING: some queries fell back to the BM25 order. Run again before comparing.")
    print(f"saved to {output_dir}")


# 6- Main
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--bm25-only", action="store_true")
    args = parser.parse_args(argv)
    rows, record = run(args.runs, args.bm25_only)
    if rows:
        save(rows, record)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(safe_error(exc))
        raise SystemExit(1) from None
