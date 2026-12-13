        # Measuring search quality: gold set, Recall@k, MRR
# Run from the project root:  streamlit run eval_app.py
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from shared_pipeline import (  # noqa: E402
    bm25_ranking,
    load_complaints,
    load_eval_queries,
    mrr,
    recall_at_k,
)

st.set_page_config(page_title="Retrieval evaluation", layout="wide")
st.title("📏 הערכת איכות החיפוש: Recall@k ו-MRR")
st.caption("8 שאילתות שתייג אדם (gold set) · שתי שיטות שליפה · שני מדדים.")

docs = load_complaints("complaints.json")
gold = load_eval_queries()
doc_by_id = {d["id"]: d["text"] for d in docs}

k = 5  # Same evaluation depth as the re-rank app and the analysis.

METHODS = {
    "BM25": lambda q: bm25_ranking(q, docs),
    "BM25 + ביטויים": lambda q: bm25_ranking(q, docs, use_bigrams=True),
}

# ---- compute everything ----
results = {}  # method -> list of per-query dicts
for name, rank_fn in METHODS.items():
    per_query = []
    for item in gold:
        ranked = rank_fn(item["query"])
        per_query.append({
            "query": item["query"],
            "relevant": item["relevant_ids"],
            "ranked": ranked,
            f"Recall@{k}": recall_at_k(ranked, item["relevant_ids"], k),
            "MRR@5": mrr(ranked[:k], item["relevant_ids"]),
        })
    results[name] = per_query

# ---- headline metrics ----
st.subheader("השורה התחתונה")
cols = st.columns(len(METHODS))
for col, (name, per_query) in zip(cols, results.items()):
    avg_recall = sum(r[f"Recall@{k}"] for r in per_query) / len(per_query)
    avg_mrr = sum(r["MRR@5"] for r in per_query) / len(per_query)
    with col:
        st.markdown(f"**{name}**")
        m1, m2 = st.columns(2)
        m1.metric(f"Recall@{k}", f"{avg_recall:.2f}")
        m2.metric("MRR@5", f"{avg_mrr:.2f}")

names = list(METHODS.keys())
same = all(
    (a[f"Recall@{k}"], a["MRR@5"]) == (b[f"Recall@{k}"], b["MRR@5"])
    for a, b in zip(results[names[0]], results[names[1]])
)
if same:
    st.info(
        "שתי השיטות מקבלות ציון זהה על הקורפוס הזה — בלי מדידה לא היינו יודעים את זה. "
        "החדשות החשובות הן דווקא השאילתות שנכשלות למטה: אותן מתקנים בשלב ה-Re-rank."
    )

# ---- per-query breakdown ----
st.subheader("פירוט לפי שאילתה")
base = results[names[0]]
table = pd.DataFrame([
    {
        "שאילתה": r["query"],
        "רלוונטיות (תיוג אנושי)": str(r["relevant"]),
        f"Recall@{k}": round(r[f"Recall@{k}"], 2),
        "MRR@5": round(r["MRR@5"], 2),
        "מיקום כל רלוונטית": str([r["ranked"].index(x) + 1 for x in r["relevant"]]),
    }
    for r in base
])
st.dataframe(table, width="stretch")

st.subheader("מה המנוע החזיר בפועל")
for r in base:
    failed = r["MRR@5"] < 1.0 or r[f"Recall@{k}"] < 1.0
    label = ("🔴 " if failed else "🟢 ") + r["query"]
    with st.expander(label):
        for rank, doc_id in enumerate(r["ranked"][:k], start=1):
            mark = "✅" if doc_id in r["relevant"] else "▫️"
            st.write(f"{mark} **{rank}.** [{doc_id}] {doc_by_id[doc_id]}")
        missing = [x for x in r["relevant"] if x not in r["ranked"][:k]]
        for m in missing:
            pos = r["ranked"].index(m) + 1
            st.warning(f"פנייה רלוונטית {m} נשארה בחוץ — דורגה רק במקום {pos}: “{doc_by_id[m][:70]}…”")
