#!/usr/bin/env python3
"""
Paper-trading lab: three strategies, $1,000 of fake money each, vs. holding SPY.

Every run replays the whole simulation from BACKTEST_START using daily prices,
so it is stateless and idempotent (safe to re-run any time).

Execution model (no peeking at the future):
  * Signals are computed from data up to day t's CLOSE.
  * Trades execute at day t+1's OPEN, paying COST_BPS per side.
  * Portfolios are marked to market at each day's CLOSE.
  * Fractional shares, no leverage, no shorting, no commissions.

Usage:
  python sim.py               # real data via yfinance (used by the GitHub Action)
  python sim.py --synthetic   # fake random-walk prices, for offline testing
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
UNIVERSE_CSV = ROOT / "universe.csv"
OUT_JSON = ROOT / "docs" / "data.json"

START_CAPITAL = 1000.0
COST_BPS = 5               # 0.05% per side, covers spread + slippage
BACKTEST_START = "2021-12-01"
LIVE_START = "2026-11-30"  # first day the dashboard counts as "live"
SIGNAL_PAD_DAYS = 140      # calendar days of history before start, for lookbacks
BENCHMARK = "SPY"


# --------------------------------------------------------------------------- #
# Universe
# --------------------------------------------------------------------------- #
def load_universe() -> pd.DataFrame:
    """S&P 500 members, frozen to universe.csv on the first run so the
    simulation's stock list doesn't silently change underneath it."""
    if UNIVERSE_CSV.exists():
        return pd.read_csv(UNIVERSE_CSV)
    import requests

    html = requests.get(
        "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        headers={"User-Agent": "paper-trading-lab/1.0 (personal project)"},
        timeout=30,
    ).text
    table = pd.read_html(io.StringIO(html))[0]
    uni = pd.DataFrame({
        "ticker": table["Symbol"].str.replace(".", "-", regex=False),
        "name": table["Security"],
        "sector": table["GICS Sector"],
    })
    uni.to_csv(UNIVERSE_CSV, index=False)
    return uni


# --------------------------------------------------------------------------- #
# Prices
# --------------------------------------------------------------------------- #
def download_prices(tickers: list[str], start: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    import yfinance as yf

    df = yf.download(tickers, start=start, auto_adjust=True, progress=False,
                     group_by="column", threads=True)
    opens, closes = df["Open"], df["Close"]
    keep = closes.columns[closes.notna().any()]
    return opens[keep].sort_index(), closes[keep].sort_index()


def synthetic_prices(tickers: list[str], start: str, seed: int = 7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, dt.date.today())
    n, m = len(dates), len(tickers)
    drift = rng.normal(0.0003, 0.0004, m)
    vol = rng.uniform(0.01, 0.03, m)
    rets = rng.normal(drift, vol, (n, m))
    closes = 100 * np.exp(np.cumsum(rets, axis=0))
    gap = rng.normal(0, 0.004, (n, m))
    opens = np.vstack([closes[:1], closes[:-1]]) * np.exp(gap)
    return (pd.DataFrame(opens, dates, tickers), pd.DataFrame(closes, dates, tickers))


def synthetic_universe() -> pd.DataFrame:
    rows = [(f"T{i:03d}", f"Tech Co {i}", "Information Technology") for i in range(70)]
    rows += [(f"S{i:03d}", f"Other Co {i}", "Industrials") for i in range(430)]
    return pd.DataFrame(rows, columns=["ticker", "name", "sector"])


# --------------------------------------------------------------------------- #
# Strategies: each returns target weights {ticker: weight} or None (= hold).
# --------------------------------------------------------------------------- #
class Signals:
    def __init__(self, closes: pd.DataFrame):
        self.closes = closes
        self.ret1 = closes.pct_change(1, fill_method=None)
        self.ret21 = closes.pct_change(21, fill_method=None)
        self.ret63 = closes.pct_change(63, fill_method=None)


def equal_weight(tickers) -> dict[str, float]:
    tickers = list(tickers)
    return {t: 1.0 / len(tickers) for t in tickers} if tickers else {}


def make_strategies(sig: Signals, universe: pd.DataFrame):
    sp = [t for t in universe["ticker"] if t in sig.closes.columns]
    tech = [t for t in universe.loc[universe["sector"] == "Information Technology", "ticker"]
            if t in sig.closes.columns]

    def tech_leaders(d, n_since):
        return equal_weight(sig.ret21.loc[d, tech].dropna().nlargest(5).index)

    def bounce_back(d, n_since):
        return equal_weight(sig.ret1.loc[d, sp].dropna().nsmallest(10).index)

    def momentum(d, n_since):
        if n_since is not None and n_since < 5:
            return None
        return equal_weight(sig.ret63.loc[d, sp].dropna().nlargest(10).index)

    def buy_hold_spy(d, n_since):
        return None if n_since is not None else {BENCHMARK: 1.0}

    return [
        dict(id="tech", name="Tech leaders", color="#0a84ff",
             rule="Holds the 5 S&P 500 tech stocks with the best 1-month return. "
                  "Re-ranks every day.", fn=tech_leaders),
        dict(id="bounce", name="Bounce-back buyer", color="#ff9f0a",
             rule="Buys the 10 S&P 500 stocks that fell the most today, sells them "
                  "the next day. A bet that losers rebound.", fn=bounce_back),
        dict(id="momentum", name="Momentum rider", color="#30d158",
             rule="Holds the 10 S&P 500 stocks with the best 3-month run. "
                  "Rebalances every 5 trading days.", fn=momentum),
        dict(id="spy", name="S&P 500 (SPY)", color="#8e8e93", benchmark=True,
             rule="Buy $1,000 of SPY and hold. The bar to beat.", fn=buy_hold_spy),
    ]


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
def simulate(strategy, opens: pd.DataFrame, closes: pd.DataFrame, dates) -> dict:
    cost_rate = COST_BPS / 10_000
    cash, shares = START_CAPITAL, {}
    pending, last_rebalance_i = None, None
    equity, trades = [], []
    total_costs, n_trades = 0.0, 0

    def price(frame, d, t):
        p = frame.at[d, t] if t in frame.columns else np.nan
        if pd.isna(p):  # halted / missing: fall back to last known close
            hist = closes.loc[:d, t].dropna() if t in closes.columns else []
            p = hist.iloc[-1] if len(hist) else np.nan
        return float(p)

    for i, d in enumerate(dates):
        # 1) execute yesterday's signal at today's open
        if pending is not None:
            value = cash + sum(sh * price(opens, d, t) for t, sh in shares.items())
            tradable = {t: w for t, w in pending.items()
                        if t in opens.columns and not pd.isna(opens.at[d, t])}
            wsum = sum(tradable.values())
            tradable = {t: w / wsum for t, w in tradable.items()} if wsum else {}

            cur_val = {t: sh * price(opens, d, t) for t, sh in shares.items()}
            tgt_val = {t: w * value for t, w in tradable.items()}
            names = set(cur_val) | set(tgt_val)
            turnover = sum(abs(tgt_val.get(t, 0) - cur_val.get(t, 0)) for t in names)
            cost = turnover * cost_rate
            scale = (value - cost) / value if value else 0
            tgt_val = {t: v * scale for t, v in tgt_val.items()}

            for t in sorted(names):
                delta = tgt_val.get(t, 0) - cur_val.get(t, 0)
                if abs(delta) >= 0.01:
                    trades.append(dict(d=d.strftime("%Y-%m-%d"), t=t,
                                       side="BUY" if delta > 0 else "SELL",
                                       amt=round(abs(delta), 2),
                                       px=round(price(opens, d, t), 2)))
                    n_trades += 1
            shares = {t: v / price(opens, d, t) for t, v in tgt_val.items() if v > 0}
            cash = value - cost - sum(tgt_val.values())
            total_costs += cost
            last_rebalance_i = i
            pending = None

        # 2) mark to market at close
        value = cash + sum(sh * price(closes, d, t) for t, sh in shares.items())
        equity.append(value)

        # 3) compute signal from today's close, to trade at tomorrow's open
        n_since = None if last_rebalance_i is None else i - last_rebalance_i
        if not shares and last_rebalance_i is None:
            n_since = None
        pending = strategy["fn"](d, n_since)

    last = dates[-1]
    holdings = sorted(
        [dict(t=t, value=round(sh * price(closes, last, t), 2)) for t, sh in shares.items()],
        key=lambda h: -h["value"])
    return dict(equity=[round(v, 2) for v in equity], holdings=holdings,
                cash=round(cash, 2), next_targets=sorted(pending) if pending else None,
                trades=trades[-40:][::-1], n_trades=n_trades,
                costs=round(total_costs, 2))


def stats(equity: list[float], dates, live_start: str) -> dict:
    e = pd.Series(equity, index=dates)
    rets = e.pct_change().dropna()
    dd = (e / e.cummax() - 1).min()
    vol = rets.std() * math.sqrt(252) if len(rets) > 1 else 0.0
    sharpe = (rets.mean() * 252) / vol if vol else 0.0
    live = e[e.index >= pd.Timestamp(live_start)]
    live_base = e[e.index < pd.Timestamp(live_start)]
    live_ret = None
    if len(live) and len(live_base):
        live_ret = live.iloc[-1] / live_base.iloc[-1] - 1
    years = max((e.index[-1] - e.index[0]).days / 365.25, 1 / 365.25)
    cagr = (e.iloc[-1] / START_CAPITAL) ** (1 / years) - 1
    return dict(
        value=round(e.iloc[-1], 2),
        cagr=round(float(cagr), 5),
        total_ret=round(e.iloc[-1] / START_CAPITAL - 1, 5),
        day_ret=round(rets.iloc[-1], 5) if len(rets) else 0.0,
        max_dd=round(float(dd), 5),
        vol=round(float(vol), 4),
        sharpe=round(float(sharpe), 2),
        up_days=round(float((rets > 0).mean()), 3) if len(rets) else 0.0,
        live_ret=None if live_ret is None else round(float(live_ret), 5),
    )


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default=str(OUT_JSON))
    args = ap.parse_args()

    pad_start = (pd.Timestamp(BACKTEST_START) - pd.Timedelta(days=SIGNAL_PAD_DAYS)).strftime("%Y-%m-%d")
    if args.synthetic:
        universe = synthetic_universe()
        opens, closes = synthetic_prices(list(universe["ticker"]) + [BENCHMARK], pad_start)
    else:
        universe = load_universe()
        opens, closes = download_prices(list(universe["ticker"]) + [BENCHMARK], pad_start)

    sig = Signals(closes)
    dates = closes.index[closes.index >= pd.Timestamp(BACKTEST_START)]
    names = dict(zip(universe["ticker"], universe["name"]))
    names[BENCHMARK] = "SPDR S&P 500 ETF"

    out = []
    for s in make_strategies(sig, universe):
        r = simulate(s, opens, closes, dates)
        for h in r["holdings"]:
            h["name"] = names.get(h["t"], h["t"])
        out.append(dict(id=s["id"], name=s["name"], color=s["color"], rule=s["rule"],
                        benchmark=s.get("benchmark", False),
                        stats=stats(r["equity"], dates, LIVE_START), **r))

    payload = dict(
        updated=dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"),
        synthetic=args.synthetic,
        start_capital=START_CAPITAL, cost_bps=COST_BPS,
        backtest_start=BACKTEST_START, live_start=LIVE_START,
        dates=[d.strftime("%Y-%m-%d") for d in dates],
        strategies=out,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, separators=(",", ":")))
    for s in out:
        st = s["stats"]
        print(f"{s['name']:<20} ${st['value']:>9,.2f}  {st['total_ret']:+.1%}  "
              f"maxDD {st['max_dd']:.1%}  trades {s['n_trades']}  costs ${s['costs']}")


if __name__ == "__main__":
    main()
