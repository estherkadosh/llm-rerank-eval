"""How sure are the Recall@5 and MRR@5 gains, and what do they cost? No model calls: it reads output/rankings.json.

python uncertainty.py    writes output/uncertainty.json
"""
import json
import random
from pathlib import Path

from shared_pipeline import build_prompt, load_complaints, mrr, recall_at_k

# 1- Config
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
TOP_K = 5
REPS = 10_000
SEED = 0
PRICE = {"model": "gpt-6-luna", "input": 0.10, "output": 0.50, "unit": "USD per million tokens", "checked": "2026-12-16"}


# 2- Per-query scores from the saved run
def per_query(saved):
    rows = {}
    for q in saved["queries"]:
        rows.setdefault("bm25", []).append((recall_at_k(q["bm25_order"], q["relevant_ids"], TOP_K), mrr(q["bm25_order"][:TOP_K], q["relevant_ids"])))
    for block in saved["rerank"]:
        if block["run"] != 1:
            continue
        rows[block["candidates"]] = [(recall_at_k(r, q["relevant_ids"], TOP_K), mrr(r[:TOP_K], q["relevant_ids"]))
                                     for r, q in zip(block["rankings"], saved["queries"], strict=True)]
    return rows


def runs_agree(saved):
    """The three runs: same scores per query? same rankings?"""
    by_n = {}
    for block in saved["rerank"]:
        pairs = zip(block["rankings"], saved["queries"], strict=True)
        scores = [(recall_at_k(r, q["relevant_ids"], TOP_K), mrr(r[:TOP_K], q["relevant_ids"])) for r, q in pairs]
        by_n.setdefault(block["candidates"], []).append((scores, block["rankings"]))
    return {"scores": all(all(s == runs[0][0] for s, _ in runs) for runs in by_n.values()),
            "rankings": all(all(r == runs[0][1] for _, r in runs) for runs in by_n.values())}


# 3- Paired bootstrap over queries: resample the same queries for both systems
def bootstrap(a, b, reps=REPS, seed=SEED):
    rnd = random.Random(seed)
    n = len(a)
    diffs, means_b = [], []
    for _ in range(reps):
        idx = [rnd.randrange(n) for _ in range(n)]
        diffs.append(sum(b[i] - a[i] for i in idx) / n)
        means_b.append(sum(b[i] for i in idx) / n)
    diffs.sort()
    means_b.sort()

    def ci(xs):
        return [round(xs[int(0.025 * reps)], 3), round(xs[int(0.975 * reps) - 1], 3)]
    return {"mean": round(sum(b) / n, 3), "ci95": ci(means_b), "gain": round(sum(b[i] - a[i] for i in range(n)) / n, 3), "gain_ci95": ci(diffs),
            "share_of_resamples_with_gain_above_0": round(sum(d > 0 for d in diffs) / reps, 3)}


# 4- Tokens and cost per query, from the exact prompts the analysis sends
def tokens(saved, docs, n):
    import tiktoken  # o200k_base, an estimate for this model family
    enc = tiktoken.get_encoding("o200k_base")
    doc_by_id = {d["id"]: d["text"] for d in docs}
    ins = [len(enc.encode(build_prompt(q["query"], q["bm25_order"][:n], doc_by_id, TOP_K))) for q in saved["queries"]]
    reply = len(enc.encode("[4, 13, 1, 7, 2]"))
    return sum(ins) / len(ins), reply


def main():
    saved = json.loads((OUTPUT_DIR / "rankings.json").read_text(encoding="utf-8"))
    rows = per_query(saved)
    docs = load_complaints()
    out = {"source": "output/rankings.json", "date_of_run": saved["date"], "queries": len(saved["queries"]), "reps": REPS, "seed": SEED,
           "runs_agree": runs_agree(saved), "price": PRICE, "bm25": {}, "rerank": []}
    base_r, base_m = [x[0] for x in rows["bm25"]], [x[1] for x in rows["bm25"]]
    out["bm25"] = {"recall@5": bootstrap(base_r, base_r)["mean"], "recall_ci95": bootstrap(base_r, base_r)["ci95"],
                   "mrr@5": bootstrap(base_m, base_m)["mean"], "mrr_ci95": bootstrap(base_m, base_m)["ci95"]}
    for n in sorted(k for k in rows if k != "bm25"):
        rec, rr = [x[0] for x in rows[n]], [x[1] for x in rows[n]]
        tin, tout = tokens(saved, docs, n)
        cost = (tin * PRICE["input"] + tout * PRICE["output"]) / 1e6
        rb, mb = bootstrap(base_r, rec), bootstrap(base_m, rr)
        out["rerank"].append({"candidates": n, "recall@5": rb, "mrr@5": mb, "input_tokens_per_query": round(tin), "output_tokens_per_query": tout,
                              "usd_per_1000_queries": round(1000 * cost, 4),
                              "usd_per_1000_queries_per_recall_point": round(1000 * cost / (100 * rb["gain"]), 5) if rb["gain"] > 0 else None})
    (OUTPUT_DIR / "uncertainty.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return out


if __name__ == "__main__":
    o = main()
    for r in o["rerank"]:
        print(r["candidates"], r["recall@5"], r["mrr@5"]["gain"], r["mrr@5"]["gain_ci95"], r["input_tokens_per_query"], r["usd_per_1000_queries"])
