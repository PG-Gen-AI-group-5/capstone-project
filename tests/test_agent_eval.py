from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.agent_eval import (
    apply_platt,
    attach_outcomes,
    common_days,
    explanation_checks,
    fit_platt,
    rater_agreement,
    sample_rating_plans,
)


def test_platt_recovers_known_mapping():
    rng = np.random.default_rng(7)
    n = 20000
    x = rng.normal(0, 1.5, n)                       # latent score, P(up) = sigmoid(x)
    up = (rng.random(n) < 1 / (1 + np.exp(-x))).astype(float)
    confidence = 1 / (1 + np.exp(-2 * x))           # sigmoid(2x)
    fit = fit_platt(confidence, up)
    assert abs(fit["a"] - 0.5) < 0.1                # logit(c) = 2x, so the slope is 1/2
    assert abs(fit["b"]) < 0.1
    assert fit["n"] == n
    p = apply_platt(confidence, fit["a"], fit["b"])
    assert np.mean((p - up) ** 2) < np.mean((confidence - up) ** 2)


def test_explanation_checks_flag_a_fake_quote():
    results = [
        {"plan": {"plan_id": "p1", "symbol": "AAA", "trade_date": "2025-07-01", "direction": "up",
                  "take_trade": True, "confidence": 0.6,
                  "citations": [{"evidence_id": "e1", "quote": "order win"},
                                {"evidence_id": "e1", "quote": "a sentence that is not in the source"}]},
         "evidence": [{"evidence_id": "e1", "symbol": "AAA", "kind": "announcement",
                       "published_at": "2025-06-20", "title": "Order",
                       "text": "The company reported an order win of Rs 500 crore."}],
         "verdict": {"verdict": "accept", "rule_flags": []}},
        {"plan": {"plan_id": "p2", "symbol": "BBB", "trade_date": "2025-07-02", "direction": "down",
                  "take_trade": False, "confidence": 0.4, "citations": []},
         "evidence": [],
         "verdict": {"verdict": "reject", "rule_flags": ["RR_LOW"]}},
    ]
    checks = explanation_checks(results).set_index("plan_id")
    assert checks.loc["p1", "n_citations"] == 2
    assert checks.loc["p1", "n_valid_citations"] == 1
    assert checks.loc["p1", "quote_accuracy"] == 0.5
    assert checks.loc["p1", "citation_coverage"] == 1.0
    assert checks.loc["p2", "citation_coverage"] != checks.loc["p2", "citation_coverage"]  # NaN
    assert checks.loc["p2", "n_critic_flags"] == 1


def test_rater_agreement_hand_made_sheet():
    identical = pd.DataFrame({
        "faithfulness_1": [1, 2, 3, 4], "faithfulness_2": [1, 2, 3, 4],
        "faithfulness_3": [1, 2, 3, 4], "usefulness_1": [5, 4, 3, 2],
        "usefulness_2": [5, 4, 3, 2], "usefulness_3": [5, 4, 3, 2],
    })
    got = rater_agreement(identical)
    assert got["n"] == 4
    assert got["spearman_faithfulness"] == 1.0
    assert got["agree_within_1_usefulness"] == 1.0
    reversed_third = identical.assign(faithfulness_3=[4, 3, 2, 1])
    got = rater_agreement(reversed_third)
    assert abs(got["spearman_faithfulness"] - (-1 / 3)) < 1e-9
    assert abs(got["agree_within_1_faithfulness"] - 2 / 3) < 1e-9


def test_outcome_join_uses_the_plan_holding_days():
    d1, d2 = pd.Timestamp("2025-07-01"), pd.Timestamp("2025-07-02")
    labels = pd.DataFrame({
        "symbol": ["AAA", "AAA", "BBB"], "trade_date": [d1, d2, d2],
        "fwd_ret_2": [0.01, -0.02, 0.03], "up_2": [1.0, 0.0, 1.0],
        "fwd_ret_3": [0.05, -0.06, 0.07], "up_3": [1.0, 0.0, 1.0],
        "up_1": [1.0, 0.0, 1.0], "up_5": [0.0, 1.0, 0.0],
    })
    plans = pd.DataFrame({
        "plan_id": ["a", "b", "c"], "symbol": ["AAA", "AAA", "BBB"],
        "trade_date": [d1, d2, d2], "direction": ["up", "down", "up"],
        "holding_days": [2, 3, 2], "confidence": [0.6, 0.4, 0.7],
    })
    joined = attach_outcomes(plans, labels)
    assert list(joined["fwd_ret"]) == [0.01, -0.06, 0.03]     # 2d, 3d, 2d
    assert list(joined["up"]) == [1.0, 0.0, 1.0]
    assert list(joined["up_5"]) == [0.0, 1.0, 0.0]
    assert list(joined["correct"]) == [1.0, 1.0, 1.0]         # down called down on the 3d label


def test_rating_sample_is_stratified_and_reproducible():
    plans = pd.DataFrame({
        "plan_id": [f"p{i}" for i in range(30)], "symbol": "AAA",
        "trade_date": pd.bdate_range("2025-07-01", periods=30),
        "verdict": ["accept"] * 20 + ["reject"] * 10,
        "setup": "breakout", "rationale": "r",
    })
    first = sample_rating_plans(plans, n=10, seed=42)
    second = sample_rating_plans(plans, n=10, seed=42)
    assert first["plan_id"].tolist() == second["plan_id"].tolist()
    assert (first["verdict"] == "accept").sum() == 7       # 10 * 20/30 = 6.67 -> 7
    assert (first["verdict"] == "reject").sum() == 3


def test_common_days_is_the_intersection_and_warns_about_short_runs(capsys):
    d1, d2, d3 = (pd.Timestamp("2025-07-01"), pd.Timestamp("2025-07-02"), pd.Timestamp("2025-07-03"))
    days = common_days({"agents_test": {d1, d2, d3}, "no_critic": {d1, d2, d3}, "abl_no_memory": {d2, d3}})
    assert days == {d2, d3}
    out = capsys.readouterr().out
    assert "abl_no_memory" in out and "fewer" in out
    assert "agents_test" not in out
