import json
from pathlib import Path

import uncertainty

OUT = Path(__file__).resolve().parent.parent / "output" / "uncertainty.json"


def test_bootstrap_of_identical_systems_has_no_gain():
    b = uncertainty.bootstrap([0.5, 1.0, 0.0], [0.5, 1.0, 0.0], reps=500)
    assert b["gain"] == 0 and b["gain_ci95"] == [0.0, 0.0]


def test_bootstrap_interval_contains_the_mean_gain():
    b = uncertainty.bootstrap([0, 0, 1, 1], [1, 0, 1, 1], reps=2000)
    assert b["gain_ci95"][0] <= b["gain"] <= b["gain_ci95"][1]


def test_saved_analysis_reproduces_and_grows_with_n():
    saved = json.loads(OUT.read_text(encoding="utf-8"))
    assert uncertainty.main() == saved
    tokens = [r["input_tokens_per_query"] for r in saved["rerank"]]
    assert tokens == sorted(tokens) and saved["runs_agree"]["scores"]
