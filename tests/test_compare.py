from __future__ import annotations

import pandas as pd

from src.evaluation.compare import cap_per_day, decision_days


def test_decision_days_every_nth_from_start():
    days = pd.bdate_range("2025-06-25", periods=10)          # 1 Jul is the 5th business day
    prices = pd.DataFrame({"trade_date": list(days) + list(days), "symbol": ["AAA"] * 10 + ["BBB"] * 10})
    got = decision_days(prices, "2025-07-01", 2)
    window = days[days >= pd.Timestamp("2025-07-01")]
    assert list(got) == list(window[::2])                    # positions 0, 2, 4 of the window
    assert list(got) == list(days[[4, 6, 8]])


def test_cap_per_day_keeps_the_strongest_setups():
    d1, d2 = pd.Timestamp("2025-07-01"), pd.Timestamp("2025-07-02")
    c = pd.DataFrame({"trade_date": [d1] * 4 + [d2] * 2,
                      "symbol": ["A", "B", "C", "D", "E", "F"],
                      "rs_nifty_20": [0.01, 0.09, 0.05, 0.07, -0.02, 0.03]})
    got = cap_per_day(c, 3)
    assert list(got["symbol"]) == ["B", "C", "D", "E", "F"]  # top 3 of day 1, then both of day 2
    assert set(got["trade_date"]) == {d1, d2}
