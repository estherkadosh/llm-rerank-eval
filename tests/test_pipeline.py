"""No network: metrics, gold set, reply parsing, and the saved results."""
import csv
import json

import pytest

import rerank_analysis as ra
import shared_pipeline as sp


# 1- Gold set
def test_gold_set_is_complete_and_valid():
    ids = {d["id"] for d in sp.load_complaints()}
    gold = sp.load_eval_queries()
    assert len(ids) == 21
    assert len(gold) == 10
    assert all(g["relevant_ids"] and set(g["relevant_ids"]) <= ids for g in gold)


# 2- Metrics
def test_metrics():
    assert sp.recall_at_k([1, 2, 3], [3, 9], 3) == 0.5
    assert sp.recall_at_k([1], [], 5) == 0.0
    assert sp.mrr([7, 8, 9], [9]) == pytest.approx(1 / 3)
    assert sp.mrr([1, 2], [5]) == 0.0


# 3- Model replies
@pytest.mark.parametrize("text", ['[4, 99]', '["4"]', '{"a": 1}', "4, 2", "", None, "[true]"])
def test_bad_replies_are_rejected(text):
    with pytest.raises(ValueError):
        sp.parse_candidate_ids(text, [4, 2, 1])


def test_good_replies():
    assert sp.parse_candidate_ids("```json\n[4, 2, 4]\n```", [4, 2, 1]) == [4, 2]


def test_short_reply_is_topped_up_and_counted():
    assert sp.complete_ranking([3], [1, 2, 3], 3) == ([3, 1, 2], True)
    assert sp.complete_ranking([3, 1, 2], [1, 2, 3], 3) == ([3, 1, 2], False)


# 4- Saved numbers come from the saved rankings
def test_table_matches_rankings():
    record = json.loads((ra.OUTPUT_DIR / "rankings.json").read_text(encoding="utf-8"))
    with (ra.OUTPUT_DIR / "comparison_table.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    gold = sp.load_eval_queries()
    docs = sp.load_complaints()
    base = ra.score([sp.bm25_ranking(g["query"], docs) for g in gold], gold)
    for row in rows:
        runs = [x["rankings"] for x in record["rerank"] if x["candidates"] == int(row["candidates"])]
        scores = [ra.score(r, gold) for r in runs]
        assert len(runs) == int(row["runs"])
        assert float(row["recall@5_bm25"]) == round(base[0], 3)
        assert float(row["mrr@5_bm25"]) == round(base[1], 3)
        assert float(row["recall@5_rerank_mean"]) == round(ra.mean(s[0] for s in scores), 3)
        assert float(row["mrr@5_rerank_mean"]) == round(ra.mean(s[1] for s in scores), 3)
        assert row["fallbacks"] == "0"


# 5- The experiment, with a fake model that keeps the BM25 order
def test_run_with_fake_model(monkeypatch):
    monkeypatch.setattr(ra, "CALLS_PER_MINUTE", 10**9)
    monkeypatch.setattr(ra, "model_client", lambda: object())
    monkeypatch.setattr(ra, "generate_ranking", lambda client, prompt: "not json")
    rows, record = ra.run(runs=1)
    assert [r["candidates"] for r in rows] == [5, 10, 15]
    assert all(r["fallbacks"] == 10 for r in rows)
    assert all(r["recall@5_rerank_mean"] == r["recall@5_bm25"] for r in rows)
    assert len(record["rerank"]) == 3
