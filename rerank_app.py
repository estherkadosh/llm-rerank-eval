# Two stages: cheap BM25 retrieval brings candidates, the LLM re-ranks them
# Run from the project root:  streamlit run rerank_app.py
from safe_errors import safe_error
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from shared_pipeline import (  # noqa: E402
    MODEL, PROVIDER, generate_ranking,
    bm25_ranking,
    model_client,
    load_complaints,
    load_eval_queries,
    mrr,
    recall_at_k,
    parse_candidate_ids,
)

CANDIDATES = 10  # stage 1 brings this many
TOP_K = 5        # stage 2 returns this many, re-ordered


# ------------------------------------------------------------------
# Ingredient — the LLM as a re-ranker
# ------------------------------------------------------------------
def llm_rerank(client, query: str, candidate_ids: list[int], doc_by_id: dict, stats) -> list[int]:
    """Ask the model to pick and order the best TOP_K out of the candidates.
    If anything goes wrong, fall back to the BM25 order — never crash a demo."""

    listing = "\n".join(f"[{cid}] {doc_by_id[cid]}" for cid in candidate_ids)
    prompt = (
        "לפניך שאילתת חיפוש ורשימת פניות מועמדות.\n"
        f"שאילתה: {query}\n\nמועמדות:\n{listing}\n\n"
        f"בחר את {TOP_K} הפניות הרלוונטיות ביותר לשאילתה וסדר אותן מהרלוונטית ביותר.\n"
        f"החזר אך ורק מערך JSON של מספרי הפניות, למשל: [4, 13, 1, 7, 2]"
    )
    try:
        numbers = parse_candidate_ids(generate_ranking(client, prompt), candidate_ids)
    except Exception as exc:
        st.warning(safe_error(exc))
        numbers = []

    # keep only real candidates, drop repeats, top up from BM25 order if needed
    reranked = [n for i, n in enumerate(numbers) if n in candidate_ids and n not in numbers[:i]]
    if len(reranked) < min(TOP_K, len(candidate_ids)):
        stats["fallback_queries"] += 1
    for cid in candidate_ids:
        if len(reranked) >= TOP_K:
            break
        if cid not in reranked:
            reranked.append(cid)
    return reranked[:TOP_K]


# ------------------------------------------------------------------
# UI
# ------------------------------------------------------------------
st.set_page_config(page_title="LLM re-rank", layout="wide")
st.title("🔁 שלב שני: Re-rank עם LLM")
st.caption(f"שלב 1: BM25 מהיר מביא {CANDIDATES} מועמדות · שלב 2: המודל מסדר מחדש את {TOP_K} הראשונות · אותם מדדים כמו בעמוד ההערכה.")

st.caption(f"ספק: {PROVIDER} · מודל: {MODEL}")

docs = load_complaints("complaints.json")
gold = load_eval_queries()
doc_by_id = {d["id"]: d["text"] for d in docs}

if st.button(f"▶️ הרץ הערכה מלאה ({len(gold)} שאילתות = {len(gold)} קריאות LLM)"):
    try:
        client = model_client()
    except Exception as exc:
        st.error(safe_error(exc))
        st.stop()
    stats = {"fallback_queries": 0}
    rows = []
    progress = st.progress(0.0)
    for i, item in enumerate(gold):
        query, relevant = item["query"], item["relevant_ids"]
        bm25_order = bm25_ranking(query, docs)
        candidates = bm25_order[:CANDIDATES]
        reranked = llm_rerank(client, query, candidates, doc_by_id, stats)
        rows.append({
            "query": query, "relevant": relevant,
            "before": bm25_order[:TOP_K], "after": reranked, "candidates": candidates,
        })
        progress.progress((i + 1) / len(gold))
    st.session_state["demo10"] = rows
    st.session_state["demo10_fallbacks"] = stats["fallback_queries"]

if "demo10" in st.session_state:
    rows = st.session_state["demo10"]
    n = len(rows)
    fallbacks = st.session_state.get("demo10_fallbacks", 0)
    if fallbacks:
        st.warning(f"Evaluation incomplete: {fallbacks}/{n} queries have results filled from BM25. Run again before comparing model scores.")
    else:
        st.caption(f"Queries with results filled from BM25: 0/{n}")

    before_recall = sum(recall_at_k(r["before"], r["relevant"], TOP_K) for r in rows) / n
    after_recall = sum(recall_at_k(r["after"], r["relevant"], TOP_K) for r in rows) / n
    before_mrr = sum(mrr(r["before"], r["relevant"]) for r in rows) / n
    after_mrr = sum(mrr(r["after"], r["relevant"]) for r in rows) / n

    st.subheader("לפני ואחרי")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Recall@{TOP_K} — BM25 בלבד", f"{before_recall:.2f}")
    c2.metric(f"Recall@{TOP_K} — אחרי Re-rank", f"{after_recall:.2f}", delta=f"{after_recall - before_recall:+.2f}")
    c3.metric("MRR@5 — BM25 בלבד", f"{before_mrr:.2f}")
    c4.metric("MRR@5 — אחרי Re-rank", f"{after_mrr:.2f}", delta=f"{after_mrr - before_mrr:+.2f}")

    st.subheader("איך זזו הדירוגים")
    for r in rows:
        improved = mrr(r["after"], r["relevant"]) > mrr(r["before"], r["relevant"]) or \
            recall_at_k(r["after"], r["relevant"], TOP_K) > recall_at_k(r["before"], r["relevant"], TOP_K)
        icon = "⬆️ " if improved else "↔️ "
        with st.expander(icon + r["query"]):
            col_before, col_after = st.columns(2)
            with col_before:
                st.markdown("**לפני (BM25)**")
                for rank, cid in enumerate(r["before"], 1):
                    mark = "✅" if cid in r["relevant"] else "▫️"
                    st.write(f"{mark} {rank}. [{cid}] {doc_by_id[cid][:55]}…")
            with col_after:
                st.markdown("**אחרי (Re-rank)**")
                for rank, cid in enumerate(r["after"], 1):
                    mark = "✅" if cid in r["relevant"] else "▫️"
                    old = r["before"].index(cid) + 1 if cid in r["before"] else f">{TOP_K}"
                    st.write(f"{mark} {rank}. [{cid}] (היה {old}) {doc_by_id[cid][:45]}…")
            outside = [x for x in r["relevant"] if x not in r["candidates"]]
            if outside:
                st.warning(
                    f"פניות רלוונטיות {outside} לא נכללו ב-{CANDIDATES} המועמדות של שלב 1 — "
                    "Re-rank מסדר רק את מה שנשלף. את זה מתקנים בשליפה עצמה, לא בשלב הדירוג."
                )
