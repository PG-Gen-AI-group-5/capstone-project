"""Indian equity delivery costs (task 17.2). Rates come from config.yaml `backtest.costs`.

Brokerage is charged per order: the flat fee or `brokerage_max_pct` of the order value, whichever
is lower. No rounding is applied (brokers round some charges to the rupee or paisa).
"""
from __future__ import annotations


def trade_costs(buy_value: float, sell_value: float, c: dict) -> dict:
    """Each cost component in INR for one buy order and one sell order. Pass 0 for a side not traded."""
    turnover = buy_value + sell_value
    out = {
        "brokerage": sum(min(c["brokerage_per_order"], c["brokerage_max_pct"] * v)
                         for v in (buy_value, sell_value) if v > 0),
        "stt": c["stt"] * turnover,
        "exchange_txn": c["exchange_txn"] * turnover,
        "sebi_fee": c["sebi_fee"] * turnover,
        "stamp_duty": c["stamp_duty"] * buy_value,
        "dp_charge": c["dp_charge_per_sell"] if sell_value > 0 else 0.0,
    }
    out["gst"] = c["gst"] * (out["brokerage"] + out["exchange_txn"] + out["sebi_fee"])
    out["total"] = sum(out.values())
    return out
