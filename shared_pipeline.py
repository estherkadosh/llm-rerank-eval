# shared_pipeline.py
# ------------------------------------------------------------------
# Shared infrastructure for the two-stage retrieval project: data loading,
# tokenisation, BM25, the retrieval metrics and the LLM re-ranking helpers.
# ------------------------------------------------------------------
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"


# ---------- data ----------

def load_complaints(filename: str = "complaints.json") -> list[dict]:
    """Load a complaints file from the data/ directory."""
    with open(DATA_DIR / filename, encoding="utf-8") as f:
        return json.load(f)


def load_eval_queries(filename: str = "eval_queries.json") -> list[dict]:
    """Load the gold set: [{'query': str, 'relevant_ids': [int, ...]}, ...]"""
    with open(DATA_DIR / filename, encoding="utf-8") as f:
        return json.load(f)


# ---------- tokenization ----------

def tokenize(text: str) -> list[str]:
    """Lowercase, keep Hebrew/Latin/digits, split on everything else."""
    text = text.lower()
    text = re.sub(r"[^0-9a-z\u0590-\u05FF]+", " ", text)
    return [t for t in text.split() if len(t) > 1]


def bigrams(tokens: list[str]) -> list[str]:
    """Two-word phrases, exactly like Demo 3 in the previous session."""
    return [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]


# ---------- BM25 (needs: pip install rank_bm25) ----------

def build_bm25(token_lists: list[list[str]]):
    from rank_bm25 import BM25Okapi
    return BM25Okapi(token_lists, k1=1.5, b=0.75)


def bm25_ranking(query: str, docs: list[dict], use_bigrams: bool = False) -> list[int]:
    """Return complaint ids, best match first."""
    def rep(text):
        toks = tokenize(text)
        return toks + bigrams(toks) if use_bigrams else toks

    bm25 = build_bm25([rep(d["text"]) for d in docs])
    scores = bm25.get_scores(rep(query))
    order = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
    return [docs[i]["id"] for i in order]


# ---------- retrieval metrics (Part 3 ingredients) ----------

def recall_at_k(ranked_ids: list[int], relevant_ids: list[int], k: int) -> float:
    """What share of the truly relevant docs made it into the top k?"""
    relevant = set(relevant_ids)
    if not relevant:
        print("Warning: relevance label has no IDs; Recall is 0.0.")
        return 0.0
    hits = len(set(ranked_ids[:k]) & relevant)
    return hits / len(relevant)


def mrr(ranked_ids: list[int], relevant_ids: list[int]) -> float:
    """1 / rank of the FIRST relevant result (0 if none found)."""
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


# One provider and configuration for both entry points. Secrets come from environment.
PROVIDER = "openai"
MODEL = os.getenv("RERANK_MODEL") or "gpt-6-luna"  # empty counts as unset


def model_client():
    from openai import OpenAI
    return OpenAI(max_retries=0)


def generate_ranking(client, prompt):
    response = client.chat.completions.create(
        model=MODEL, reasoning_effort="none", temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content


def parse_candidate_ids(text, candidate_ids):
    """Accept only a JSON list of integer candidate IDs."""
    text = (text or "").strip()
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].strip()
        if text.startswith("json"):
            text = text[4:].strip()
    values = json.loads(text)
    if not isinstance(values, list) or any(
        type(value) is not int or value not in candidate_ids for value in values
    ):
        raise ValueError("Invalid candidate IDs")
    return list(dict.fromkeys(values))


# ---------- re-ranking (one implementation for the analysis and the demo) ----------

def build_prompt(query, candidate_ids, doc_by_id, top_k):
    listing = "\n".join(f"[{cid}] {doc_by_id[cid]}" for cid in candidate_ids)
    return (
        "לפניך שאילתת חיפוש ורשימת פניות מועמדות.\n"
        f"שאילתה: {query}\n\nמועמדות:\n{listing}\n\n"
        f"בחר את {top_k} הפניות הרלוונטיות ביותר וסדר אותן לפי רלוונטיות.\n"
        "החזר רק מערך JSON של מספרי הפניות, למשל: [4, 13, 1, 7, 2]"
    )


def complete_ranking(model_ids, candidate_ids, top_k):
    """Top up a short reply from the BM25 order. Returns (ids, used_fallback)."""
    ranked = [cid for cid in dict.fromkeys(model_ids) if cid in candidate_ids][:top_k]
    wanted = min(top_k, len(candidate_ids))
    used_fallback = len(ranked) < wanted
    ranked += [cid for cid in candidate_ids if cid not in ranked][:wanted - len(ranked)]
    return ranked, used_fallback
