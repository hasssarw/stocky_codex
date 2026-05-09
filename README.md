# Stocksy Research Terminal

Streamlit app for S&P 500 stock ranking, local price caching, and strategy backtesting.

## Run

```powershell
python -m pip install -r requirements.txt
streamlit run stocksy.py
```

## Workflow

1. Start the app.
2. Pick the benchmark, usually `SPY`.
3. Use **Update missing price data** to populate or refresh the price database.
4. Select a strategy and travel date.
5. Review ranked picks, TradingView charts, point-in-time forward returns, and walk-forward backtests.

## Strategies

- **Stocksy Momentum Pulse**: the original 8-point EMA, slope, volume, and candle score.
- **Trend Quality**: persistent multi-horizon momentum with volatility and drawdown checks.
- **Breakout Confirmation**: price near recent highs with short-term momentum and volume expansion.
- **Risk-Adjusted Momentum**: momentum divided by realized volatility.
- **Dip Rebound**: short-term pullbacks inside stronger longer-term trends.

Historical returns use adjusted close where available, so dividends and splits are reflected in the return calculations.

## Storage

By default the app stores price history in a local SQLite file named `stocksy.sqlite`. That is fine on a desktop, but Streamlit Cloud files can be reset when the app restarts.

For Streamlit Cloud, create a managed PostgreSQL database such as Neon, Supabase, or Railway and set one of these secrets:

```toml
STOCKSY_DATABASE_URL = "postgresql://..."
```

or:

```toml
DATABASE_URL = "postgresql://..."
```

When that value is present, the app stores symbols, cached prices, and update logs in cloud PostgreSQL instead of the local SQLite file.

The database is kept compact for small cloud instances. It stores daily `open`, `high`, `low`, `close`, `adj_close`, and `volume` rows plus symbol metadata and update logs. Strategy features, scores, and backtest curves are recomputed from cached prices instead of being stored as duplicated derived columns.

## Return Windows

The forward return window is measured in market sessions. A session is one trading day, so 5 sessions is roughly one week, 21 is roughly one month, 63 is roughly one quarter, 126 is roughly half a trading year, and 252 is roughly one trading year.

## Charts

The app includes TradingView charts for the currently ranked top picks. The default chart theme is light so it matches the rest of the app; switch the chart theme in the sidebar if needed.
