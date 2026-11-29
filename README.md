# Paper Trading Lab

Three strategies, $1,000 of fake money each, measured against holding SPY. Results show up at `jacobsilva.me/lab-76hpqu7w/`.

| Strategy | Rule |
|---|---|
| Tech leaders | Holds the 5 S&P 500 Information Technology stocks with the best 21-day return. Re-ranks daily. |
| Bounce-back buyer | Buys the 10 S&P 500 stocks with the worst 1-day return and holds them for one day. |
| Momentum rider | Holds the 10 S&P 500 stocks with the best 63-day return. Rebalances every 5 trading days. |
| S&P 500 (SPY) | Buy and hold. This is the benchmark. |

## How it runs

- On weekdays after the market closes, `.github/workflows/update.yml` runs `sim.py`. The script downloads daily prices with yfinance and replays every strategy from `BACKTEST_START`. It writes `docs/data.json` and deploys `docs/` to GitHub Pages.
- Signals are computed at the close, and trades fill at the next day's open. Each trade pays 5 bps per side for spread and slippage.
- The first run freezes the S&P 500 member list into `universe.csv`. Delete that file to refresh the list.
- Everything is recomputed on every run, so you can re-run it any time. You can also change a rule and push, and the whole history updates.

## Setup (one time)

1. Create a repo named **`lab-76hpqu7w`** (the repo name becomes the URL path) and push these files.
2. Go to Settings → Pages → Build and deployment → Source and choose **GitHub Actions**.
3. Go to Actions → "Update simulation" → **Run workflow** to do the first run.
4. Open `https://jacobsilva.me/lab-76hpqu7w/`.

## Local testing

```bash
pip install -r requirements.txt
python sim.py --synthetic        # fake prices, no network
python sim.py                    # real prices
cd docs && python -m http.server # then open http://localhost:8000
```

## Tweaking

Settings are at the top of `sim.py`: `START_CAPITAL`, `COST_BPS`, `BACKTEST_START` and `LIVE_START`. Strategies are in `make_strategies()`. Each one is a function that returns `{ticker: weight}` to rebalance, or `None` to keep its current holdings.
