from safe_errors import safe_error, error_status
"""Full evaluation: 3 candidate settings x N queries of model calls, with retries."""
from pathlib import Path
import time
import csv
from shared_pipeline import (
    PROVIDER, MODEL, model_client, generate_ranking, load_complaints, load_eval_queries,
    bm25_ranking, recall_at_k, mrr, parse_candidate_ids,
)

TOP_K = 5
CALLS_PER_MINUTE = 60
# Two topics the gold set does NOT cover yet, each matching exactly two complaints:
# 3 = order never arrived, 12 = marked delivered but no package;
# 15 = can't update the address in the app, 20 = can't delete the saved card.
# All IDs were checked against the 21 supplied complaints.
NEW_QUERIES = [
    {"query": "החבילה שלי בכלל לא הגיעה אליי", "relevant_ids": [3, 12]},
    {"query": "אי אפשר לשנות פרטים בחשבון שלי באפליקציה", "relevant_ids": [15, 20]},
]


def llm_rerank(client, query, candidate_ids, doc_by_id, stats, top_k=TOP_K):
    listing = "\n".join(f"[{cid}] {doc_by_id[cid]}" for cid in candidate_ids)
    prompt = (
        "לפניך שאילתת חיפוש ורשימת פניות מועמדות.\n"
        f"שאילתה: {query}\n\nמועמדות:\n{listing}\n\n"
        f"בחר את {top_k} הפניות הרלוונטיות ביותר וסדר אותן לפי רלוונטיות.\n"
        "החזר רק מערך JSON של מספרי הפניות, למשל: [4, 13, 1, 7, 2]"
    )
    numbers = []
    for attempt in range(3):                       # try again after a rate-limit error
        time.sleep(60 / CALLS_PER_MINUTE)          # stay under the per-minute limit
        stats["model_calls"] += 1                  # count every request we send, also failed ones
        try:
            text = generate_ranking(client, prompt)
            numbers = parse_candidate_ids(text, candidate_ids)
            break
        except Exception as exc:
            if error_status(exc) == 429 or type(exc).__name__ == "RateLimitError":
                print("  rate limit (429): waiting a minute, then trying again")
                time.sleep(60)
                continue
            print(safe_error(exc))
            break
    valid = list(dict.fromkeys(n for n in numbers if n in candidate_ids))
    used_fallback = len(valid) < min(top_k, len(candidate_ids))
    if used_fallback:
        stats["fallback_queries"] += 1
    for cid in candidate_ids:
        if len(valid) >= top_k:
            break
        if cid not in valid:
            valid.append(cid)
    return valid[:top_k]


def evaluate(queries, docs, client, stats, candidates_k=10):
    doc_by_id = {d["id"]: d["text"] for d in docs}
    results = []
    for item in queries:
        q, relevant = item["query"], item["relevant_ids"]
        order = bm25_ranking(q, docs)
        reranked = llm_rerank(client, q, order[:candidates_k], doc_by_id, stats)
        results.append({"query": q, "relevant": relevant,
                        "before": order[:TOP_K], "after": reranked})
        print(f"done: {q[:40]}")
    return results


def compute_metrics(results):
    n = len(results)
    rb, ra = (sum(recall_at_k(r[key], r["relevant"], TOP_K) for r in results) / n
              for key in ("before", "after"))
    mb, ma = (sum(mrr(r[key], r["relevant"]) for r in results) / n
              for key in ("before", "after"))
    return rb, ra, mb, ma


def main(output_dir=None):
    docs = load_complaints("complaints.json")
    gold = load_eval_queries("eval_queries.json")
    print(f"Loaded {len(docs)} complaints and {len(gold)} queries")
    gold_extended = gold + NEW_QUERIES
    print(f"Extended gold set: {len(gold_extended)} queries")
    client = model_client()
    stats = {"model_calls": 0, "fallback_queries": 0}
    rows = []
    best_score, best_cfg = (-1, -1), {}
    # CANDIDATES=5 and TOP_K=5 keep the same five items: re-ranking cannot
    # change Recall@5; only their order (and therefore MRR) can change.
    for cand in [5, 10, 15]:
        print(f"\n--- Testing CANDIDATES={cand} ---")
        previous = stats["fallback_queries"]
        results = evaluate(gold_extended, docs, client, stats, candidates_k=cand)
        rb, ra, mb, ma = compute_metrics(results)
        fallback_count = stats["fallback_queries"] - previous
        print(f"Queries with results filled from BM25: {fallback_count}/{len(gold_extended)}")
        rows.append({"CANDIDATES": cand, "provider": PROVIDER, "model": MODEL,
                     "query_count": len(gold_extended), "fallback_count": fallback_count,
                     f"Recall@{TOP_K} BM25": round(rb, 3),
                     f"Recall@{TOP_K} Rerank": round(ra, 3),
                     "MRR@5 BM25": round(mb, 3), "MRR@5 Rerank": round(ma, 3),
                     "MRR@5 improvement": round(ma - mb, 3)})
        if (ma, ra) > best_score:               # best MRR; on a tie, the better Recall wins
            best_score = (ma, ra)
            best_cfg = {"CANDIDATES": cand, "MRR@5_after": round(ma, 3), f"Recall@{TOP_K}_after": round(ra, 3)}
    print("\n=== Comparison Table ===")
    for row in rows:
        print(row)
    if not stats["fallback_queries"]:
        print(f"Best configuration in this test set: {best_cfg}")
    else:
        print("Comparison incomplete; no best configuration selected.")
    print(f"Model calls made (attempted SDK requests): {stats['model_calls']}")
    print(f"Queries using fallback across all rounds: {stats['fallback_queries']}")
    if stats["fallback_queries"]:
        print("WARNING: some queries fell back to the BM25 order, so the comparison is not reliable. Run again.")
    output = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parent / "output"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "comparison_table.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Table saved to output/comparison_table.csv")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(safe_error(exc))
        raise SystemExit(1) from None
