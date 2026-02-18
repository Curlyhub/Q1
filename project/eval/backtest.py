from __future__ import annotations

import numpy as np


def run_backtest(
    p1: np.ndarray,
    p2: np.ndarray,
    expected_delta: np.ndarray,
    costs_bps: float = 25.0,
    theta1: float = 0.6,
    theta2: float = 0.6,
):
    pnl = []
    trades = 0
    wins = 0
    for long_p, short_p, d in zip(p1, p2, expected_delta):
        trade = 0.0
        if long_p > theta1 and d - costs_bps > 0:
            trade = d - costs_bps
        elif short_p > theta2 and -d - costs_bps > 0:
            trade = -d - costs_bps
        if trade != 0.0:
            trades += 1
            wins += int(trade > 0)
            pnl.append(trade)
    if not pnl:
        return {"trades": 0, "win_rate": 0.0, "total_pnl_bps": 0.0, "sharpe": 0.0, "max_drawdown": 0.0}
    pnl_arr = np.asarray(pnl)
    equity = np.cumsum(pnl_arr)
    peak = np.maximum.accumulate(equity)
    dd = peak - equity
    sharpe = float(pnl_arr.mean() / (pnl_arr.std() + 1e-8) * np.sqrt(252))
    return {
        "trades": trades,
        "win_rate": wins / trades,
        "total_pnl_bps": float(pnl_arr.sum()),
        "sharpe": sharpe,
        "max_drawdown": float(dd.max()),
    }
