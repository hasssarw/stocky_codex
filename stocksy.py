from __future__ import annotations

import os
import base64
import json
import math
import sqlite3
import tomllib
from datetime import date, datetime, timedelta, timezone
from html import escape
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf


APP_DIR = Path(__file__).resolve().parent
DB_PATH = APP_DIR / "stocksy.sqlite"
LOCAL_UNIVERSE_PATH = APP_DIR / "sandp500.json"
DEFAULT_BENCHMARK = "SPY"
SP500_WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
DATABASE_URL_KEYS = ("STOCKSY_DATABASE_URL", "DATABASE_URL")
DISPLAY_THEMES = ("Light", "Dark")

STRATEGY_NAMES = [
    "Stocksy Momentum Pulse",
    "Trend Quality",
    "Breakout Confirmation",
    "Risk-Adjusted Momentum",
    "Dip Rebound",
]

STRATEGY_DETAILS = {
    "Stocksy Momentum Pulse": {
        "short": "The rebuilt version of the original Stocksy score.",
        "detail": (
            "Scores eight binary checks: positive 5, 13 and 21 session slopes, "
            "13-session volume above 21 and 48-session volume by at least 5%, "
            "13 EMA within -2% to +5% of the 21 EMA, close above open, and close "
            "above the 13 EMA."
        ),
    },
    "Trend Quality": {
        "short": "Ranks persistent trends with cleaner risk behavior.",
        "detail": (
            "Blends 126, 63 and 21 session returns, EMA stack quality, distance "
            "from 63-session highs, lower volatility and milder drawdowns."
        ),
    },
    "Breakout Confirmation": {
        "short": "Looks for fresh strength backed by volume.",
        "detail": (
            "Ranks stocks close to 63-session highs, with positive 5 and 21 "
            "session returns, expanding volume and a positive daily candle."
        ),
    },
    "Risk-Adjusted Momentum": {
        "short": "Prioritizes momentum per unit of realized volatility.",
        "detail": (
            "Combines multi-horizon momentum divided by 21-session annualized "
            "volatility, then rewards lower volatility and shallower drawdowns."
        ),
    },
    "Dip Rebound": {
        "short": "Finds pullbacks inside longer-term uptrends.",
        "detail": (
            "Rewards strong 126-session trends where the last week is weak, "
            "price remains above the 48 EMA, and drawdown is contained."
        ),
    },
}

RANK_METHODS = {
    "Selected strategy score": ("strategy_score", True, "Strategy score"),
    "13-session normalized slope": ("slope_13_normal", True, "13-session slope"),
    "21-session return": ("return_21", True, "21-session return"),
    "63-session return": ("return_63", True, "63-session return"),
    "126-session return": ("return_126", True, "126-session return"),
    "Volume surge": ("volume_surge", True, "Volume surge"),
    "Risk-adjusted momentum": ("risk_adjusted_momentum", True, "Risk-adjusted momentum"),
    "Lowest 21-session volatility": ("volatility_21", False, "21-session volatility"),
    "Drawdown resilience": ("drawdown_63", True, "63-session drawdown"),
}

DISPLAY_COLUMNS = [
    "rank",
    "symbol",
    "name",
    "rank_score",
    "strategy_score",
    "close",
    "return_21",
    "return_63",
    "return_126",
    "slope_13_normal",
    "volume_surge",
    "volatility_21",
    "drawdown_63",
]


SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS symbols (
    symbol TEXT PRIMARY KEY,
    yf_symbol TEXT NOT NULL,
    name TEXT,
    universe TEXT,
    last_seen TEXT
);

CREATE TABLE IF NOT EXISTS prices (
    symbol TEXT NOT NULL,
    date TEXT NOT NULL,
    open REAL,
    high REAL,
    low REAL,
    close REAL,
    adj_close REAL,
    volume REAL,
    source TEXT DEFAULT 'yfinance',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS update_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    symbols_requested INTEGER,
    rows_written INTEGER,
    start_date TEXT,
    end_date TEXT,
    status TEXT,
    message TEXT
);
"""

POSTGRES_SCHEMA = """
CREATE TABLE IF NOT EXISTS symbols (
    symbol TEXT PRIMARY KEY,
    yf_symbol TEXT NOT NULL,
    name TEXT,
    universe TEXT,
    last_seen TEXT
);

CREATE TABLE IF NOT EXISTS prices (
    symbol TEXT NOT NULL,
    date DATE NOT NULL,
    open DOUBLE PRECISION,
    high DOUBLE PRECISION,
    low DOUBLE PRECISION,
    close DOUBLE PRECISION,
    adj_close DOUBLE PRECISION,
    volume DOUBLE PRECISION,
    source TEXT DEFAULT 'yfinance',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS update_log (
    id BIGSERIAL PRIMARY KEY,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    symbols_requested INTEGER,
    rows_written INTEGER,
    start_date TEXT,
    end_date TEXT,
    status TEXT,
    message TEXT
);
"""


class StocksyDatabase:
    def __init__(self, conn: Any, kind: str, label: str, detail: str) -> None:
        self.conn = conn
        self.kind = kind
        self.label = label
        self.detail = detail

    def sql(self, statement: str) -> str:
        if self.kind == "postgres":
            return statement.replace("?", "%s")
        return statement

    def execute(self, statement: str, params: Iterable[Any] | None = None) -> Any:
        return self.conn.execute(self.sql(statement), tuple(params or ()))

    def executemany(self, statement: str, rows: Iterable[Iterable[Any]]) -> Any:
        if self.kind == "postgres":
            with self.conn.cursor() as cur:
                return cur.executemany(self.sql(statement), rows)
        return self.conn.executemany(self.sql(statement), rows)

    def executescript(self, script: str) -> None:
        if self.kind == "sqlite":
            self.conn.executescript(script)
            return
        for statement in script.split(";"):
            statement = statement.strip()
            if statement:
                self.conn.execute(statement)

    def commit(self) -> None:
        self.conn.commit()

    def read_sql(
        self,
        statement: str,
        params: Iterable[Any] | None = None,
        parse_dates: list[str] | None = None,
    ) -> pd.DataFrame:
        if self.kind == "postgres":
            with self.conn.cursor() as cur:
                cur.execute(self.sql(statement), tuple(params or ()))
                rows = cur.fetchall()
                columns = [column.name for column in cur.description] if cur.description else []
            frame = pd.DataFrame(rows, columns=columns)
            for column in parse_dates or []:
                if column in frame.columns:
                    frame[column] = pd.to_datetime(frame[column])
            return frame
        return pd.read_sql_query(
            self.sql(statement),
            self.conn,
            params=list(params or []),
            parse_dates=parse_dates,
        )


st.set_page_config(
    page_title="Stocksy Research Terminal",
    page_icon="ST",
    layout="wide",
)


def style_app() -> None:
    st.markdown(
        """
        <style>
        :root {
            --bg: #f5f7fb;
            --panel: #ffffff;
            --ink: #111827;
            --muted: #64748b;
            --line: #dbe3ef;
            --accent: #0f766e;
            --accent-blue: #2563eb;
            --warn: #b45309;
            --bad: #b91c1c;
        }
        .stApp {
            background: var(--bg);
            color: var(--ink);
        }
        .block-container {
            max-width: 1500px;
            padding-top: 1.2rem;
            padding-bottom: 2.5rem;
        }
        [data-testid="stSidebar"] {
            background: #ffffff;
            border-right: 1px solid var(--line);
        }
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"],
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"],
        [data-testid="stWidgetLabel"] p {
            color: #334155 !important;
        }
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] input,
        div[data-baseweb="textarea"] textarea {
            background-color: #ffffff !important;
            color: var(--ink) !important;
            border-color: #cbd5e1 !important;
        }
        div[data-baseweb="select"] span,
        div[data-baseweb="input"] input,
        div[data-baseweb="textarea"] textarea {
            color: var(--ink) !important;
        }
        div[data-baseweb="tag"] {
            background-color: #e0f2fe !important;
            color: #075985 !important;
        }
        div[data-baseweb="tag"] span {
            color: #075985 !important;
        }
        .stButton > button {
            background: #ffffff;
            color: var(--ink);
            border: 1px solid #cbd5e1;
        }
        .stButton > button[kind="primary"] {
            background: var(--accent);
            color: #ffffff;
            border: 1px solid var(--accent);
        }
        h1, h2, h3 {
            letter-spacing: 0;
        }
        .terminal-header {
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            gap: 24px;
            padding: 18px 20px;
            border: 1px solid var(--line);
            border-radius: 8px;
            background: var(--panel);
            box-shadow: 0 12px 30px rgba(15, 23, 42, 0.06);
            margin-bottom: 16px;
        }
        .terminal-title {
            margin: 0;
            font-size: 34px;
            line-height: 1.08;
            font-weight: 760;
            color: var(--ink);
        }
        .terminal-subtitle {
            margin: 8px 0 0 0;
            color: var(--muted);
            font-size: 15px;
            max-width: 780px;
        }
        .terminal-badge {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 8px 10px;
            border: 1px solid #b7d7d3;
            border-radius: 8px;
            color: #115e59;
            background: #edfafa;
            font-size: 13px;
            font-weight: 700;
            white-space: nowrap;
        }
        .context-grid {
            display: grid;
            grid-template-columns: 1.15fr 0.85fr;
            gap: 12px;
            margin: 8px 0 16px 0;
        }
        .context-card {
            border: 1px solid var(--line);
            border-radius: 8px;
            background: var(--panel);
            padding: 14px 16px;
        }
        .context-label {
            color: var(--muted);
            font-size: 12px;
            font-weight: 760;
            text-transform: uppercase;
        }
        .context-title {
            margin-top: 5px;
            color: var(--ink);
            font-size: 18px;
            font-weight: 760;
        }
        .context-body {
            margin-top: 5px;
            color: #334155;
            font-size: 13px;
            line-height: 1.45;
        }
        .context-note {
            margin-top: 9px;
            border-left: 3px solid var(--accent);
            padding-left: 10px;
            color: #475569;
            font-size: 13px;
            line-height: 1.4;
        }
        .metric-row {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 12px;
            margin: 8px 0 16px 0;
        }
        .metric-card {
            padding: 14px 15px;
            border: 1px solid var(--line);
            border-radius: 8px;
            background: var(--panel);
        }
        .metric-label {
            color: var(--muted);
            font-size: 12px;
            font-weight: 700;
            text-transform: uppercase;
        }
        .metric-value {
            color: var(--ink);
            font-size: 24px;
            font-weight: 760;
            line-height: 1.2;
            margin-top: 6px;
        }
        .metric-note {
            color: var(--muted);
            font-size: 12px;
            margin-top: 4px;
        }
        .panel {
            border: 1px solid var(--line);
            border-radius: 8px;
            background: var(--panel);
            padding: 16px;
        }
        .strategy-grid {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 10px;
            margin: 8px 0 10px 0;
        }
        .strategy-card {
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 12px;
            background: #ffffff;
            min-height: 128px;
        }
        .strategy-card strong {
            color: var(--ink);
            display: block;
            margin-bottom: 6px;
        }
        .strategy-card span {
            color: var(--muted);
            font-size: 13px;
            line-height: 1.35;
        }
        .small-muted {
            color: var(--muted);
            font-size: 13px;
        }
        @media (max-width: 1050px) {
            .terminal-header {
                display: block;
            }
            .terminal-badge {
                margin-top: 12px;
            }
            .context-grid {
                grid-template-columns: 1fr;
            }
            .metric-row,
            .strategy-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        @media (max-width: 700px) {
            .metric-row,
            .strategy-grid {
                grid-template-columns: 1fr;
            }
            .terminal-title {
                font-size: 27px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_config_value(keys: Iterable[str]) -> str | None:
    for key in keys:
        value = os.environ.get(key)
        if value:
            return value
    try:
        for key in keys:
            value = st.secrets.get(key) or st.secrets.get(key.lower())
            if value:
                return str(value)
    except Exception:
        pass
    secrets_path = APP_DIR / ".streamlit" / "secrets.toml"
    if secrets_path.exists():
        with secrets_path.open("rb") as fh:
            local_secrets = tomllib.load(fh)
        for key in keys:
            value = local_secrets.get(key) or local_secrets.get(key.lower())
            if value:
                return str(value)
    return None


def make_local_database() -> StocksyDatabase:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return StocksyDatabase(
        conn=conn,
        kind="sqlite",
        label="Storage: Local SQLite",
        detail=f"Local file: {DB_PATH.name}",
    )


def make_cloud_database(database_url: str) -> StocksyDatabase:
    parsed = urlparse(database_url)
    if parsed.scheme not in {"postgres", "postgresql"}:
        raise ValueError("Only PostgreSQL DATABASE_URL values are supported for cloud storage.")
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError(
            "Install psycopg[binary] to use a cloud PostgreSQL database."
        ) from exc
    conn = psycopg.connect(database_url)
    host = parsed.hostname or "PostgreSQL"
    return StocksyDatabase(
        conn=conn,
        kind="postgres",
        label="Storage: Cloud PostgreSQL",
        detail=f"Connected host: {host}",
    )


@st.cache_resource
def get_connection() -> StocksyDatabase:
    database_url = get_config_value(DATABASE_URL_KEYS)
    db = make_cloud_database(database_url) if database_url else make_local_database()
    init_db(db)
    return db


def init_db(conn: StocksyDatabase) -> None:
    conn.executescript(POSTGRES_SCHEMA if conn.kind == "postgres" else SQLITE_SCHEMA)
    conn.execute("DROP INDEX IF EXISTS idx_prices_symbol_date")
    conn.commit()


def to_yfinance_symbol(symbol: str) -> str:
    return symbol.strip().upper().replace(".", "-")


def normalize_symbol(symbol: str) -> str:
    return symbol.strip().upper().replace("-", ".")


def parse_ticker_input(value: str) -> list[str]:
    pieces = value.replace("\n", ",").replace(" ", ",").split(",")
    return sorted({normalize_symbol(piece) for piece in pieces if piece.strip()})


def load_local_universe() -> pd.DataFrame:
    with LOCAL_UNIVERSE_PATH.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    rows = data.get("companies", [])
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=["symbol", "name", "yf_symbol", "universe"])
    frame["symbol"] = frame["symbol"].map(normalize_symbol)
    frame["yf_symbol"] = frame["symbol"].map(to_yfinance_symbol)
    frame["universe"] = "S&P 500 local"
    return frame[["symbol", "yf_symbol", "name", "universe"]].drop_duplicates("symbol")


def load_wikipedia_universe() -> pd.DataFrame:
    tables = pd.read_html(SP500_WIKI_URL)
    raw = tables[0]
    frame = raw.rename(columns={"Symbol": "symbol", "Security": "name"})
    frame = frame[["symbol", "name"]].copy()
    frame["symbol"] = frame["symbol"].map(normalize_symbol)
    frame["yf_symbol"] = frame["symbol"].map(to_yfinance_symbol)
    frame["universe"] = "S&P 500 current"
    return frame[["symbol", "yf_symbol", "name", "universe"]].drop_duplicates("symbol")


def upsert_symbols(conn: StocksyDatabase, symbols: pd.DataFrame) -> None:
    if symbols.empty:
        return
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for row in symbols.itertuples(index=False):
        rows.append((row.symbol, row.yf_symbol, row.name, row.universe, now))
    conn.executemany(
        """
        INSERT INTO symbols (symbol, yf_symbol, name, universe, last_seen)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(symbol) DO UPDATE SET
            yf_symbol = excluded.yf_symbol,
            name = COALESCE(excluded.name, symbols.name),
            universe = excluded.universe,
            last_seen = excluded.last_seen
        """,
        rows,
    )
    conn.commit()


def ensure_universe(conn: StocksyDatabase) -> pd.DataFrame:
    count = conn.execute("SELECT COUNT(*) FROM symbols").fetchone()[0]
    if count == 0:
        upsert_symbols(conn, load_local_universe())
        add_benchmark_symbol(conn, DEFAULT_BENCHMARK)
    return read_symbols(conn)


def add_benchmark_symbol(conn: StocksyDatabase, symbol: str) -> None:
    symbol = symbol.strip().upper()
    frame = pd.DataFrame(
        [
            {
                "symbol": symbol,
                "yf_symbol": symbol,
                "name": "S&P 500 benchmark" if symbol in {"SPY", "^GSPC", "VOO"} else symbol,
                "universe": "Benchmark",
            }
        ]
    )
    upsert_symbols(conn, frame)


def add_custom_symbols(conn: StocksyDatabase, symbols: Iterable[str]) -> None:
    clean = sorted({normalize_symbol(symbol) for symbol in symbols if symbol})
    if not clean:
        return
    frame = pd.DataFrame(
        {
            "symbol": clean,
            "yf_symbol": [to_yfinance_symbol(symbol) for symbol in clean],
            "name": clean,
            "universe": "Custom",
        }
    )
    upsert_symbols(conn, frame)


def read_symbols(conn: StocksyDatabase) -> pd.DataFrame:
    return conn.read_sql(
        "SELECT symbol, yf_symbol, name, universe, last_seen FROM symbols ORDER BY symbol",
    )


def get_coverage(conn: StocksyDatabase, symbols: list[str] | None = None) -> pd.DataFrame:
    params: list[str] = []
    where = ""
    if symbols:
        placeholders = ",".join("?" for _ in symbols)
        where = f"WHERE symbol IN ({placeholders})"
        params = symbols
    return conn.read_sql(
        f"""
        SELECT
            symbol,
            MIN(date) AS first_date,
            MAX(date) AS last_date,
            COUNT(*) AS rows
        FROM prices
        {where}
        GROUP BY symbol
        ORDER BY symbol
        """,
        params=params,
    )


def log_update_start(
    conn: StocksyDatabase,
    symbols_requested: int,
    start_date: date,
    end_date: date,
) -> int:
    statement = """
        INSERT INTO update_log
            (started_at, symbols_requested, rows_written, start_date, end_date, status)
        VALUES (?, ?, 0, ?, ?, 'running')
        """
    if conn.kind == "postgres":
        statement += " RETURNING id"
    cur = conn.execute(
        statement,
        (
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            symbols_requested,
            start_date.isoformat(),
            end_date.isoformat(),
        ),
    )
    log_id = int(cur.fetchone()[0] if conn.kind == "postgres" else cur.lastrowid)
    conn.commit()
    return log_id


def log_update_end(
    conn: StocksyDatabase,
    log_id: int,
    rows_written: int,
    status: str,
    message: str = "",
) -> None:
    conn.execute(
        """
        UPDATE update_log
        SET completed_at = ?, rows_written = ?, status = ?, message = ?
        WHERE id = ?
        """,
        (
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            rows_written,
            status,
            message[:900],
            log_id,
        ),
    )
    conn.commit()


def download_prices_for_batch(
    batch: list[str],
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    requested = {to_yfinance_symbol(symbol): symbol for symbol in batch}
    yfinance_symbols = list(requested.keys())
    if not yfinance_symbols:
        return pd.DataFrame()

    raw = yf.download(
        tickers=yfinance_symbols,
        start=start_date.isoformat(),
        end=(end_date + timedelta(days=1)).isoformat(),
        group_by="ticker",
        auto_adjust=False,
        progress=False,
        threads=True,
    )
    if raw.empty:
        return pd.DataFrame()

    frames: list[pd.DataFrame] = []
    if isinstance(raw.columns, pd.MultiIndex):
        top_level = set(str(value) for value in raw.columns.get_level_values(0))
        for yf_symbol, symbol in requested.items():
            if yf_symbol not in top_level:
                continue
            sub = raw[yf_symbol].copy()
            normalized = normalize_download_frame(sub, symbol)
            if not normalized.empty:
                frames.append(normalized)
    else:
        symbol = requested[yfinance_symbols[0]]
        normalized = normalize_download_frame(raw.copy(), symbol)
        if not normalized.empty:
            frames.append(normalized)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def normalize_download_frame(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    frame = frame.reset_index()
    rename_map = {
        "Date": "date",
        "Datetime": "date",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "adj_close",
        "Volume": "volume",
    }
    frame = frame.rename(columns=rename_map)
    if "date" not in frame.columns:
        return pd.DataFrame()
    for column in ["open", "high", "low", "close", "adj_close", "volume"]:
        if column not in frame.columns:
            frame[column] = np.nan
    frame["symbol"] = symbol
    frame["date"] = pd.to_datetime(frame["date"]).dt.date.astype(str)
    frame = frame[["symbol", "date", "open", "high", "low", "close", "adj_close", "volume"]]
    frame = frame.dropna(subset=["close"], how="all")
    return frame


def upsert_prices(conn: StocksyDatabase, prices: pd.DataFrame) -> int:
    if prices.empty:
        return 0
    cleaned = prices.replace({np.nan: None})
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = [
        (
            row.symbol,
            row.date,
            row.open,
            row.high,
            row.low,
            row.close,
            row.adj_close,
            row.volume,
            "yfinance",
            now,
        )
        for row in cleaned.itertuples(index=False)
    ]
    conn.executemany(
        """
        INSERT INTO prices
            (symbol, date, open, high, low, close, adj_close, volume, source, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(symbol, date) DO UPDATE SET
            open = excluded.open,
            high = excluded.high,
            low = excluded.low,
            close = excluded.close,
            adj_close = excluded.adj_close,
            volume = excluded.volume,
            source = excluded.source,
            updated_at = excluded.updated_at
        """,
        rows,
    )
    conn.commit()
    return len(rows)


def update_price_cache(
    conn: StocksyDatabase,
    symbols: list[str],
    start_date: date,
    end_date: date,
    batch_size: int = 60,
) -> int:
    symbols = sorted({symbol.strip().upper() for symbol in symbols if symbol.strip()})
    if not symbols:
        return 0
    log_id = log_update_start(conn, len(symbols), start_date, end_date)
    total_rows = 0
    progress = st.progress(0, text="Downloading price history")
    status_box = st.empty()
    try:
        for offset in range(0, len(symbols), batch_size):
            batch = symbols[offset : offset + batch_size]
            status_box.write(
                f"Updating {offset + 1}-{min(offset + batch_size, len(symbols))} of {len(symbols)}"
            )
            downloaded = download_prices_for_batch(batch, start_date, end_date)
            rows = upsert_prices(conn, downloaded)
            total_rows += rows
            progress.progress(
                min(1.0, (offset + len(batch)) / len(symbols)),
                text=f"{total_rows:,} rows stored",
            )
        log_update_end(conn, log_id, total_rows, "complete")
    except Exception as exc:
        log_update_end(conn, log_id, total_rows, "failed", str(exc))
        progress.empty()
        status_box.empty()
        raise
    progress.empty()
    status_box.empty()
    return total_rows


def read_prices(
    conn: StocksyDatabase,
    symbols: list[str],
    start_date: date | None = None,
    end_date: date | None = None,
) -> pd.DataFrame:
    symbols = sorted({symbol for symbol in symbols if symbol})
    if not symbols:
        return pd.DataFrame()
    placeholders = ",".join("?" for _ in symbols)
    params: list[object] = symbols.copy()
    filters = [f"symbol IN ({placeholders})"]
    if start_date:
        filters.append("date >= ?")
        params.append(start_date.isoformat())
    if end_date:
        filters.append("date <= ?")
        params.append(end_date.isoformat())
    where = " AND ".join(filters)
    prices = conn.read_sql(
        f"""
        SELECT symbol, date, open, high, low, close, adj_close, volume
        FROM prices
        WHERE {where}
        ORDER BY symbol, date
        """,
        params=params,
        parse_dates=["date"],
    )
    if prices.empty:
        return prices
    prices["return_price"] = prices["adj_close"].where(prices["adj_close"].notna(), prices["close"])
    return prices


@st.cache_data(ttl=3600, show_spinner=False)
def read_prices_cached(
    connection_label: str,
    symbols: tuple[str, ...],
    start_date_iso: str,
    end_date_iso: str,
) -> pd.DataFrame:
    del connection_label
    conn = get_connection()
    return read_prices(
        conn,
        list(symbols),
        date.fromisoformat(start_date_iso),
        date.fromisoformat(end_date_iso),
    )


def rolling_slope(values: np.ndarray) -> float:
    if np.isnan(values).any():
        return np.nan
    x = np.arange(values.size, dtype=float)
    x_centered = x - x.mean()
    denominator = np.sum(x_centered**2)
    if denominator == 0:
        return np.nan
    y_centered = values - values.mean()
    return float(np.sum(x_centered * y_centered) / denominator)


def add_features_for_symbol(group: pd.DataFrame) -> pd.DataFrame:
    group = group.sort_values("date").copy()
    close = group["close"].astype(float)
    high = group["high"].astype(float)
    volume = group["volume"].astype(float).replace(0, np.nan)
    return_price = group["return_price"].astype(float)

    group["ema_13"] = close.ewm(span=13, adjust=False, min_periods=13).mean()
    group["ema_21"] = close.ewm(span=21, adjust=False, min_periods=21).mean()
    group["ema_48"] = close.ewm(span=48, adjust=False, min_periods=48).mean()
    group["sma_50"] = close.rolling(50, min_periods=30).mean()
    group["sma_200"] = close.rolling(200, min_periods=120).mean()

    group["vol_ema_13"] = volume.ewm(span=13, adjust=False, min_periods=13).mean()
    group["vol_ema_21"] = volume.ewm(span=21, adjust=False, min_periods=21).mean()
    group["vol_ema_48"] = volume.ewm(span=48, adjust=False, min_periods=48).mean()

    group["price_gap_13_21"] = group["ema_13"] / group["ema_21"] - 1
    group["price_gap_13_48"] = group["ema_13"] / group["ema_48"] - 1
    group["volume_surge"] = group["vol_ema_13"] / group["vol_ema_48"] - 1
    group["volume_gap_13_21"] = group["vol_ema_13"] / group["vol_ema_21"] - 1

    group["slope_5"] = close.rolling(5, min_periods=5).apply(rolling_slope, raw=True)
    group["slope_13"] = close.rolling(13, min_periods=13).apply(rolling_slope, raw=True)
    group["slope_21"] = close.rolling(21, min_periods=21).apply(rolling_slope, raw=True)
    group["slope_5_normal"] = group["slope_5"] / close
    group["slope_13_normal"] = group["slope_13"] / close
    group["slope_21_normal"] = group["slope_21"] / close

    group["return_5"] = return_price.pct_change(5)
    group["return_21"] = return_price.pct_change(21)
    group["return_63"] = return_price.pct_change(63)
    group["return_126"] = return_price.pct_change(126)
    group["daily_return"] = return_price.pct_change()
    group["volatility_21"] = group["daily_return"].rolling(21, min_periods=15).std() * math.sqrt(252)
    group["drawdown_63"] = close / high.rolling(63, min_periods=20).max() - 1
    group["distance_to_63_high"] = close / high.rolling(63, min_periods=20).max() - 1
    group["close_open_return"] = close / group["open"].replace(0, np.nan) - 1

    blended_momentum = (
        group["return_126"].fillna(0) * 0.50
        + group["return_63"].fillna(0) * 0.30
        + group["return_21"].fillna(0) * 0.20
    )
    group["risk_adjusted_momentum"] = blended_momentum / group["volatility_21"].replace(0, np.nan)
    return group


@st.cache_data(show_spinner=False)
def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    if prices.empty:
        return prices
    frames = [add_features_for_symbol(group) for _, group in prices.groupby("symbol", sort=False)]
    return pd.concat(frames, ignore_index=True)


def percentile(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if numeric.notna().sum() == 0:
        return pd.Series(0.0, index=series.index)
    ranked = numeric.rank(pct=True, ascending=higher_is_better)
    return ranked.fillna(0.0)


def score_strategy(rows: pd.DataFrame, strategy: str) -> pd.DataFrame:
    scored = rows.copy()
    if scored.empty:
        scored["strategy_score"] = pd.Series(dtype=float)
        return scored

    if strategy == "Stocksy Momentum Pulse":
        checks = pd.DataFrame(index=scored.index)
        checks["slope_5"] = scored["slope_5_normal"] >= 0
        checks["slope_13"] = scored["slope_13_normal"] >= 0
        checks["slope_21"] = scored["slope_21_normal"] >= 0
        checks["volume_13v21"] = scored["volume_gap_13_21"] >= 0.05
        checks["volume_13v48"] = scored["volume_surge"] >= 0.05
        checks["ema_13v21"] = scored["price_gap_13_21"].between(-0.02, 0.05, inclusive="both")
        checks["close_above_open"] = scored["close"] >= scored["open"]
        checks["close_above_ema13"] = scored["close"] >= scored["ema_13"]
        scored["pulse_points"] = checks.sum(axis=1)
        scored["strategy_score"] = scored["pulse_points"] / checks.shape[1] * 100
        return scored

    if strategy == "Trend Quality":
        ema_stack = (
            (scored["ema_13"] > scored["ema_21"]).astype(float)
            + (scored["ema_21"] > scored["ema_48"]).astype(float)
            + (scored["close"] > scored["sma_50"]).astype(float)
        ) / 3
        scored["strategy_score"] = 100 * (
            percentile(scored["return_126"]) * 0.25
            + percentile(scored["return_63"]) * 0.22
            + percentile(scored["return_21"]) * 0.14
            + ema_stack.fillna(0) * 0.14
            + percentile(scored["drawdown_63"]) * 0.13
            + percentile(scored["volatility_21"], higher_is_better=False) * 0.12
        )
        return scored

    if strategy == "Breakout Confirmation":
        scored["strategy_score"] = 100 * (
            percentile(scored["distance_to_63_high"]) * 0.28
            + percentile(scored["return_21"]) * 0.22
            + percentile(scored["return_5"]) * 0.16
            + percentile(scored["volume_surge"]) * 0.22
            + percentile(scored["close_open_return"]) * 0.12
        )
        return scored

    if strategy == "Risk-Adjusted Momentum":
        scored["strategy_score"] = 100 * (
            percentile(scored["risk_adjusted_momentum"]) * 0.45
            + percentile(scored["return_126"]) * 0.20
            + percentile(scored["volatility_21"], higher_is_better=False) * 0.18
            + percentile(scored["drawdown_63"]) * 0.17
        )
        return scored

    if strategy == "Dip Rebound":
        above_ema_48 = (scored["close"] > scored["ema_48"]).astype(float)
        mild_drawdown = scored["drawdown_63"].clip(-0.35, 0)
        scored["strategy_score"] = 100 * (
            percentile(scored["return_126"]) * 0.28
            + percentile(scored["return_5"], higher_is_better=False) * 0.22
            + percentile(scored["return_21"], higher_is_better=False) * 0.12
            + above_ema_48.fillna(0) * 0.18
            + percentile(mild_drawdown) * 0.20
        )
        return scored

    scored["strategy_score"] = 0.0
    return scored


def rank_rows(rows: pd.DataFrame, strategy: str, rank_method: str) -> pd.DataFrame:
    ranked = score_strategy(rows, strategy)
    metric, higher_is_better, label = RANK_METHODS[rank_method]
    if metric == "strategy_score":
        ranked["rank_score"] = ranked["strategy_score"]
        ranked["rank_value"] = ranked["strategy_score"]
    else:
        ranked["rank_score"] = percentile(ranked[metric], higher_is_better=higher_is_better) * 100
        ranked["rank_value"] = ranked[metric]
    ranked["rank_basis"] = label
    ranked = ranked.sort_values(
        by=["rank_score", "strategy_score", "return_21"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    return ranked


def find_signal_date(features: pd.DataFrame, requested_date: date, symbols: list[str]) -> pd.Timestamp | None:
    if features.empty:
        return None
    mask = (features["symbol"].isin(symbols)) & (features["date"].dt.date <= requested_date)
    dates = features.loc[mask, "date"].dropna().sort_values().unique()
    if len(dates) == 0:
        return None
    return pd.Timestamp(dates[-1])


def rank_on_date(
    features: pd.DataFrame,
    symbols: list[str],
    signal_date: pd.Timestamp,
    strategy: str,
    rank_method: str,
) -> pd.DataFrame:
    rows = features[(features["symbol"].isin(symbols)) & (features["date"] == signal_date)].copy()
    rows = rows.dropna(subset=["close"])
    return rank_rows(rows, strategy, rank_method)


def forward_return(
    features: pd.DataFrame,
    symbol: str,
    signal_date: pd.Timestamp,
    holding_sessions: int,
) -> dict[str, object] | None:
    rows = features.loc[features["symbol"] == symbol].sort_values("date").reset_index(drop=True)
    if rows.empty:
        return None
    dates = rows["date"]
    matches = rows.index[dates == signal_date].tolist()
    if not matches:
        entry_pos = int(dates.searchsorted(signal_date, side="right")) - 1
    else:
        entry_pos = matches[0]
    exit_pos = entry_pos + holding_sessions
    if entry_pos < 0 or exit_pos >= len(rows):
        return None
    entry_price = rows.loc[entry_pos, "return_price"]
    exit_price = rows.loc[exit_pos, "return_price"]
    if pd.isna(entry_price) or pd.isna(exit_price) or entry_price == 0:
        return None
    return {
        "symbol": symbol,
        "entry_date": rows.loc[entry_pos, "date"],
        "exit_date": rows.loc[exit_pos, "date"],
        "entry_price": float(entry_price),
        "exit_price": float(exit_price),
        "forward_return": float(exit_price / entry_price - 1),
    }


def point_in_time_backtest(
    features: pd.DataFrame,
    symbols: list[str],
    benchmark: str,
    signal_date: pd.Timestamp,
    strategy: str,
    rank_method: str,
    top_n: int,
    holding_sessions: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    ranked = rank_on_date(features, symbols, signal_date, strategy, rank_method).head(top_n)
    results: list[dict[str, object]] = []
    for row in ranked.itertuples(index=False):
        result = forward_return(features, row.symbol, signal_date, holding_sessions)
        if result is None:
            continue
        result["rank"] = row.rank
        result["name"] = getattr(row, "name", "")
        result["rank_score"] = row.rank_score
        result["strategy_score"] = row.strategy_score
        results.append(result)

    result_frame = pd.DataFrame(results)
    benchmark_result = forward_return(features, benchmark, signal_date, holding_sessions)
    summary: dict[str, object] = {
        "signal_date": signal_date,
        "portfolio_return": np.nan,
        "benchmark_return": np.nan,
        "alpha": np.nan,
        "win_rate": np.nan,
        "exit_date": pd.NaT,
        "completed_picks": len(result_frame),
    }
    if not result_frame.empty:
        summary["portfolio_return"] = float(result_frame["forward_return"].mean())
        summary["win_rate"] = float((result_frame["forward_return"] > 0).mean())
        summary["exit_date"] = result_frame["exit_date"].max()
    if benchmark_result is not None:
        summary["benchmark_return"] = benchmark_result["forward_return"]
        summary["benchmark_exit_date"] = benchmark_result["exit_date"]
    if not pd.isna(summary["portfolio_return"]) and not pd.isna(summary["benchmark_return"]):
        summary["alpha"] = float(summary["portfolio_return"] - summary["benchmark_return"])
    return result_frame, summary


def walk_forward_backtest(
    features: pd.DataFrame,
    symbols: list[str],
    benchmark: str,
    start_date: date,
    end_date: date,
    strategy: str,
    rank_method: str,
    top_n: int,
    holding_sessions: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    universe_dates = (
        features.loc[
            (features["symbol"].isin(symbols))
            & (features["date"].dt.date >= start_date)
            & (features["date"].dt.date <= end_date),
            "date",
        ]
        .dropna()
        .sort_values()
        .drop_duplicates()
        .reset_index(drop=True)
    )
    rows: list[dict[str, object]] = []
    for idx in range(0, len(universe_dates), holding_sessions):
        signal_date = pd.Timestamp(universe_dates.iloc[idx])
        ranked = rank_on_date(features, symbols, signal_date, strategy, rank_method).head(top_n)
        pick_returns = []
        for symbol in ranked["symbol"]:
            result = forward_return(features, symbol, signal_date, holding_sessions)
            if result is not None:
                pick_returns.append(result["forward_return"])
        benchmark_result = forward_return(features, benchmark, signal_date, holding_sessions)
        if not pick_returns or benchmark_result is None:
            continue
        portfolio_return = float(np.mean(pick_returns))
        benchmark_return = float(benchmark_result["forward_return"])
        rows.append(
            {
                "signal_date": signal_date,
                "exit_date": benchmark_result["exit_date"],
                "picks": len(pick_returns),
                "portfolio_return": portfolio_return,
                "benchmark_return": benchmark_return,
                "alpha": portfolio_return - benchmark_return,
            }
        )

    periods = pd.DataFrame(rows)
    if periods.empty:
        return periods, pd.DataFrame()
    curve = periods[["exit_date", "portfolio_return", "benchmark_return"]].copy()
    curve["Stocksy strategy"] = (1 + curve["portfolio_return"]).cumprod()
    curve["S&P benchmark"] = (1 + curve["benchmark_return"]).cumprod()
    curve = curve[["exit_date", "Stocksy strategy", "S&P benchmark"]].set_index("exit_date")
    return periods, curve


def format_pct(value: object) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value) * 100:.2f}%"


def format_num(value: object, decimals: int = 2) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value):,.{decimals}f}"


def render_html(html: str) -> None:
    if hasattr(st, "html"):
        st.html(html)
    else:
        st.markdown(html, unsafe_allow_html=True)


def strategy_display_name(strategy: str) -> str:
    if strategy == "Stocksy Momentum Pulse":
        return "Stocksy Momentum Pulse (original 8-point strategy)"
    return strategy


def holding_window_label(holding_sessions: int) -> str:
    labels = {
        5: "about 1 trading week",
        21: "about 1 trading month",
        63: "about 1 quarter",
        126: "about half a trading year",
        252: "about 1 trading year",
    }
    return labels.get(holding_sessions, f"{holding_sessions} market sessions")


def render_metric_cards(cards: list[tuple[str, str, str]]) -> None:
    html = ['<div class="metric-row">']
    for label, value, note in cards:
        html.append(
            '<div class="metric-card">'
            f'<div class="metric-label">{escape(str(label))}</div>'
            f'<div class="metric-value">{escape(str(value))}</div>'
            f'<div class="metric-note">{escape(str(note))}</div>'
            "</div>"
        )
    html.append("</div>")
    render_html("".join(html))


def render_strategy_cards() -> None:
    html = ['<div class="strategy-grid">']
    for strategy, content in STRATEGY_DETAILS.items():
        html.append(
            '<div class="strategy-card">'
            f'<strong>{escape(strategy_display_name(strategy))}</strong>'
            f'<span>{escape(content["short"])}</span>'
            "</div>"
        )
    html.append("</div>")
    render_html("".join(html))


def render_context_cards(
    strategy: str,
    rank_method: str,
    holding_sessions: int,
    benchmark: str,
    conn: StocksyDatabase,
) -> None:
    strategy_detail = STRATEGY_DETAILS[strategy]["detail"]
    rank_note = (
        "The selected strategy drives the pick order."
        if rank_method == "Selected strategy score"
        else f"Ranking override active: picks are sorted by {RANK_METHODS[rank_method][2]}, while the strategy score is still shown for comparison."
    )
    storage_note = (
        "Local SQLite is fine for desktop use. On Streamlit Cloud, set STOCKSY_DATABASE_URL or DATABASE_URL to a managed PostgreSQL database such as Neon, Supabase, or Railway so cached history survives app restarts."
        if conn.kind == "sqlite"
        else "Cloud PostgreSQL is active, so cached price history is stored outside the Streamlit app filesystem."
    )
    html = (
        '<div class="context-grid">'
        '<div class="context-card">'
        '<div class="context-label">Selected strategy</div>'
        f'<div class="context-title">{escape(strategy_display_name(strategy))}</div>'
        f'<div class="context-body">{escape(strategy_detail)}</div>'
        f'<div class="context-note">{escape(rank_note)}</div>'
        "</div>"
        '<div class="context-card">'
        '<div class="context-label">Backtest mechanism</div>'
        f'<div class="context-title">Hold {holding_sessions} market sessions</div>'
        f'<div class="context-body">The app ranks stocks on the travel date, buys the top picks at that date&apos;s adjusted close, exits {escape(holding_window_label(holding_sessions))} later, then compares the equal-weight basket with {escape(benchmark)}.</div>'
        f'<div class="context-note">{escape(conn.label)}. {escape(storage_note)}</div>'
        "</div>"
        "</div>"
    )
    render_html(html)


def chart_background(display_theme: str) -> str:
    return "#111827" if display_theme == "Dark" else "#ffffff"


def chart_text_color(display_theme: str) -> str:
    return "#e5e7eb" if display_theme == "Dark" else "#111827"


def render_rank_score_chart(ranked_top: pd.DataFrame, display_theme: str) -> None:
    chart_data = ranked_top[["symbol", "rank_score"]].copy()
    chart = (
        alt.Chart(chart_data)
        .mark_bar(color="#38bdf8" if display_theme == "Dark" else "#2563eb")
        .encode(
            x=alt.X("symbol:N", sort="-y", title=None, axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("rank_score:Q", title="Rank score", scale=alt.Scale(domain=[0, 100])),
            tooltip=[
                alt.Tooltip("symbol:N", title="Symbol"),
                alt.Tooltip("rank_score:Q", title="Rank score", format=".1f"),
            ],
        )
        .properties(height=260, background=chart_background(display_theme))
        .configure_axis(
            labelColor=chart_text_color(display_theme),
            titleColor=chart_text_color(display_theme),
            gridColor="#e2e8f0" if display_theme == "Light" else "#334155",
        )
        .configure_view(strokeOpacity=0)
    )
    st.altair_chart(chart, width="stretch")


def render_indexed_price_chart(chart_data: pd.DataFrame, display_theme: str) -> None:
    chart = (
        alt.Chart(chart_data)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("indexed_price:Q", title="Indexed price"),
            color=alt.Color("symbol:N", title="Symbol"),
            tooltip=[
                alt.Tooltip("date:T", title="Date"),
                alt.Tooltip("symbol:N", title="Symbol"),
                alt.Tooltip("indexed_price:Q", title="Indexed price", format=".2f"),
            ],
        )
        .properties(height=310, background=chart_background(display_theme))
        .configure_axis(
            labelColor=chart_text_color(display_theme),
            titleColor=chart_text_color(display_theme),
            gridColor="#e2e8f0" if display_theme == "Light" else "#334155",
        )
        .configure_legend(
            labelColor=chart_text_color(display_theme),
            titleColor=chart_text_color(display_theme),
        )
        .configure_view(strokeOpacity=0)
    )
    st.altair_chart(chart, width="stretch")


def render_backtest_curve_chart(curve: pd.DataFrame, display_theme: str) -> None:
    chart_data = (
        curve.reset_index()
        .melt(id_vars="exit_date", var_name="Series", value_name="Growth")
        .dropna()
    )
    chart = (
        alt.Chart(chart_data)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("exit_date:T", title=None),
            y=alt.Y("Growth:Q", title="Growth of $1"),
            color=alt.Color("Series:N", title=None),
            tooltip=[
                alt.Tooltip("exit_date:T", title="Date"),
                alt.Tooltip("Series:N", title="Series"),
                alt.Tooltip("Growth:Q", title="Growth", format=".2f"),
            ],
        )
        .properties(height=330, background=chart_background(display_theme))
        .configure_axis(
            labelColor=chart_text_color(display_theme),
            titleColor=chart_text_color(display_theme),
            gridColor="#e2e8f0" if display_theme == "Light" else "#334155",
        )
        .configure_legend(
            labelColor=chart_text_color(display_theme),
            titleColor=chart_text_color(display_theme),
        )
        .configure_view(strokeOpacity=0)
    )
    st.altair_chart(chart, width="stretch")


def tradingview_symbol(symbol: str) -> str:
    return "".join(char for char in symbol.upper() if char.isalnum() or char in ".-_^:")


def tradingview_html(symbol: str, display_theme: str, index: int) -> str:
    tv_symbol = tradingview_symbol(symbol)
    container_id = f"tradingview_{index}_{tv_symbol.replace('.', '_').replace('-', '_').replace('^', '')}"
    tv_theme = "dark" if display_theme == "Dark" else "light"
    return f"""
    <div class="tradingview-widget-container" style="height:420px;width:100%;">
      <div id="{container_id}" style="height:100%;width:100%;"></div>
      <script type="text/javascript" src="https://s3.tradingview.com/tv.js"></script>
      <script type="text/javascript">
      new TradingView.widget({{
        "autosize": true,
        "symbol": "{tv_symbol}",
        "interval": "D",
        "timezone": "Etc/UTC",
        "theme": "{tv_theme}",
        "style": "1",
        "locale": "en",
        "toolbar_bg": "{'#111827' if display_theme == 'Dark' else '#ffffff'}",
        "enable_publishing": false,
        "allow_symbol_change": true,
        "hide_side_toolbar": false,
        "container_id": "{container_id}"
      }});
      </script>
    </div>
    """


def html_data_url(html: str) -> str:
    encoded = base64.b64encode(html.encode("utf-8")).decode("ascii")
    return f"data:text/html;base64,{encoded}"


def render_tradingview_grid(symbols: list[str], display_theme: str) -> None:
    if not symbols:
        return
    st.subheader("TradingView charts")
    cols = st.columns(2)
    for index, symbol in enumerate(symbols[:6]):
        with cols[index % 2]:
            st.caption(symbol)
            st.iframe(
                html_data_url(tradingview_html(symbol, display_theme, index)),
                height=440,
                width="stretch",
            )


def style_rank_table(frame: pd.DataFrame):
    formatters = {
        "rank_score": "{:.1f}",
        "strategy_score": "{:.1f}",
        "close": "${:,.2f}",
        "return_21": "{:.2%}",
        "return_63": "{:.2%}",
        "return_126": "{:.2%}",
        "slope_13_normal": "{:.3%}",
        "volume_surge": "{:.2%}",
        "volatility_21": "{:.2%}",
        "drawdown_63": "{:.2%}",
    }
    visible_formatters = {key: value for key, value in formatters.items() if key in frame.columns}
    return frame.style.format(visible_formatters, na_rep="n/a")


def latest_update_log(conn: StocksyDatabase) -> pd.DataFrame:
    return conn.read_sql(
        """
        SELECT started_at, completed_at, symbols_requested, rows_written, start_date, end_date, status, message
        FROM update_log
        ORDER BY id DESC
        LIMIT 8
        """,
    )


def database_size_label(conn: StocksyDatabase) -> str:
    if conn.kind == "postgres":
        frame = conn.read_sql(
            "SELECT pg_size_pretty(pg_database_size(current_database())) AS size"
        )
        return str(frame.iloc[0]["size"]) if not frame.empty else "n/a"
    if DB_PATH.exists():
        size_mb = DB_PATH.stat().st_size / (1024 * 1024)
        return f"{size_mb:,.1f} MB"
    return "n/a"


def main() -> None:
    style_app()
    conn = get_connection()
    symbols_frame = ensure_universe(conn)

    render_html(
        f"""
        <div class="terminal-header">
            <div>
                <h1 class="terminal-title">Stocksy Research Terminal</h1>
                <p class="terminal-subtitle">
                    Rank stocks with strategy scores, travel to historical signal dates, and compare
                    forward returns against an S&P benchmark.
                </p>
            </div>
            <div class="terminal-badge">{escape(conn.label)} - {escape(conn.detail)}</div>
        </div>
        """,
    )

    with st.sidebar:
        st.header("Display")
        display_theme = st.selectbox("Chart theme", DISPLAY_THEMES, index=0)

        st.header("Universe")
        benchmark = st.selectbox("S&P benchmark", ["SPY", "^GSPC", "VOO"], index=0)
        add_benchmark_symbol(conn, benchmark)

        if st.button("Refresh S&P members", width="stretch"):
            try:
                refreshed = load_wikipedia_universe()
                upsert_symbols(conn, refreshed)
                symbols_frame = read_symbols(conn)
                st.success(f"Stored {len(refreshed):,} current S&P members.")
            except Exception as exc:
                st.warning(f"Could not refresh from Wikipedia. Local list remains active. {exc}")

        custom_symbols = st.text_area("Custom tickers", value="", height=80)
        if st.button("Add custom tickers", width="stretch"):
            parsed = parse_ticker_input(custom_symbols)
            add_custom_symbols(conn, parsed)
            symbols_frame = read_symbols(conn)
            st.success(f"Added {len(parsed):,} tickers.")

        symbols_frame = read_symbols(conn)
        tradable_symbols = symbols_frame.loc[
            symbols_frame["universe"].ne("Benchmark"), "symbol"
        ].sort_values().tolist()
        selected_symbols = st.multiselect(
            "Rank universe",
            tradable_symbols,
            default=tradable_symbols,
            max_selections=None,
        )

        st.header("Data")
        default_start = date.today() - timedelta(days=365 * 5)
        update_start = st.date_input("Cache from", value=default_start)
        update_end = st.date_input("Cache through", value=date.today())
        if st.button("Update missing price data", type="primary", width="stretch"):
            if update_start > update_end:
                st.error("Cache start date must be before cache end date.")
            else:
                needed = sorted(set(selected_symbols + [benchmark]))
                try:
                    rows = update_price_cache(conn, needed, update_start, update_end)
                    st.success(f"Stored or refreshed {rows:,} price rows.")
                    read_prices_cached.clear()
                    build_features.clear()
                except Exception as exc:
                    st.error(f"Price update failed: {exc}")

    if not selected_symbols:
        st.warning("Select at least one stock in the sidebar.")
        st.stop()

    coverage = get_coverage(conn, sorted(set(selected_symbols + [benchmark])))
    if coverage.empty:
        st.info("No cached prices yet. Use the sidebar update control to populate the database.")
        st.stop()

    earliest = pd.to_datetime(coverage["first_date"]).min().date()
    latest = pd.to_datetime(coverage["last_date"]).max().date()
    selected_price_symbols = tuple(sorted(set(selected_symbols + [benchmark])))
    prices = read_prices_cached(
        f"{conn.kind}:{conn.detail}",
        selected_price_symbols,
        earliest.isoformat(),
        latest.isoformat(),
    )
    if prices.empty:
        st.info("No usable price rows were found in the database.")
        st.stop()

    symbol_names = symbols_frame.set_index("symbol")["name"].to_dict()
    features = build_features(prices)
    features["name"] = features["symbol"].map(symbol_names).fillna(features["symbol"])

    control_1, control_2, control_3, control_4 = st.columns([1.3, 1.2, 1.0, 0.9])
    with control_1:
        strategy = st.selectbox(
            "Strategy",
            STRATEGY_NAMES,
            format_func=strategy_display_name,
            key="strategy_v2",
        )
    with control_2:
        rank_method = st.selectbox(
            "Ranking basis",
            list(RANK_METHODS.keys()),
            key="rank_method_v2",
            help="Use Selected strategy score when you want the strategy selector to control the pick order.",
        )
    with control_3:
        default_travel_date = max(earliest, latest - timedelta(days=45))
        as_of = st.date_input(
            "Travel date",
            value=default_travel_date,
            min_value=earliest,
            max_value=latest,
            help="The date used to create the historical ranking signal.",
        )
    with control_4:
        top_n = st.slider("Top picks", min_value=3, max_value=50, value=10, step=1)

    holding_sessions = st.segmented_control(
        "Forward return window",
        options=[5, 21, 63, 126, 252],
        default=21,
        format_func=lambda value: f"{value} sessions",
        help="A session is one trading day. 21 sessions is roughly one market month.",
    )
    if holding_sessions is None:
        holding_sessions = 21

    render_context_cards(strategy, rank_method, holding_sessions, benchmark, conn)

    signal_date = find_signal_date(features, as_of, selected_symbols)
    if signal_date is None:
        st.warning("No signal date is available for the selected universe and date.")
        st.stop()

    ranked_all = rank_on_date(features, selected_symbols, signal_date, strategy, rank_method)
    if ranked_all.empty:
        st.warning("No ranked rows are available for that date.")
        st.stop()

    ranked_top = ranked_all.head(top_n)
    point_results, point_summary = point_in_time_backtest(
        features=features,
        symbols=selected_symbols,
        benchmark=benchmark,
        signal_date=signal_date,
        strategy=strategy,
        rank_method=rank_method,
        top_n=top_n,
        holding_sessions=holding_sessions,
    )

    st.subheader("Backtest preview")
    cards = [
        ("Travel date", signal_date.date().isoformat(), f"{len(ranked_all):,} stocks ranked"),
        ("Top pick", ranked_top.iloc[0]["symbol"], "Highest current rank"),
        ("Basket return", format_pct(point_summary["portfolio_return"]), holding_window_label(holding_sessions)),
        ("Alpha vs S&P", format_pct(point_summary["alpha"]), f"Benchmark: {benchmark}"),
    ]
    render_metric_cards(cards)

    tabs = st.tabs(["Rankings", "Charts", "Backtest details", "Strategies", "Data"])

    with tabs[0]:
        left, right = st.columns([1.35, 1.0])
        with left:
            st.subheader("Top ranked stocks")
            table = ranked_top[[column for column in DISPLAY_COLUMNS if column in ranked_top.columns]]
            st.dataframe(style_rank_table(table), width="stretch", height=420)
        with right:
            st.subheader("Rank score")
            render_rank_score_chart(ranked_top, display_theme)
            lookup = st.text_input("Lookup symbols", value="AAPL,MSFT,NVDA")
            lookup_symbols = parse_ticker_input(lookup)
            if lookup_symbols:
                lookup_rows = ranked_all.loc[ranked_all["symbol"].isin(lookup_symbols)]
                if lookup_rows.empty:
                    st.caption("No matching symbols in the current ranked universe.")
                else:
                    lookup_table = lookup_rows[
                        [column for column in DISPLAY_COLUMNS if column in lookup_rows.columns]
                    ]
                    st.dataframe(style_rank_table(lookup_table), width="stretch", height=190)

        chart_symbols = ranked_top["symbol"].head(5).tolist()
        chart_start = signal_date - pd.Timedelta(days=365)
        chart_data = features.loc[
            (features["symbol"].isin(chart_symbols))
            & (features["date"] >= chart_start)
            & (features["date"] <= signal_date),
            ["date", "symbol", "return_price"],
        ].copy()
        if not chart_data.empty:
            chart_data["indexed_price"] = chart_data.groupby("symbol")["return_price"].transform(
                lambda series: series / series.iloc[0]
            )
            st.subheader("Indexed price history")
            render_indexed_price_chart(chart_data, display_theme)

    with tabs[1]:
        render_tradingview_grid(ranked_top["symbol"].head(6).tolist(), display_theme)

    with tabs[2]:
        st.subheader("Point-in-time test")
        if point_results.empty:
            st.warning("Not enough future price data exists for this signal date and holding window.")
        else:
            bt_cards = [
                ("Basket return", format_pct(point_summary["portfolio_return"]), "Equal-weight top picks"),
                ("S&P return", format_pct(point_summary["benchmark_return"]), benchmark),
                ("Alpha", format_pct(point_summary["alpha"]), "Basket minus benchmark"),
                ("Win rate", format_pct(point_summary["win_rate"]), f"{len(point_results):,} completed picks"),
            ]
            render_metric_cards(bt_cards)
            point_display = point_results[
                ["rank", "symbol", "name", "entry_date", "exit_date", "entry_price", "exit_price", "forward_return"]
            ].copy()
            st.dataframe(
                point_display.style.format(
                    {
                        "entry_price": "${:,.2f}",
                        "exit_price": "${:,.2f}",
                        "forward_return": "{:.2%}",
                    },
                    na_rep="n/a",
                ),
                width="stretch",
                height=300,
            )

        st.divider()
        st.subheader("Walk-forward backtest")
        available_start = max(earliest, (latest - timedelta(days=365 * 3)))
        wf_1, wf_2, wf_3 = st.columns([1, 1, 1])
        with wf_1:
            walk_start = st.date_input("Walk-forward start", value=available_start, min_value=earliest, max_value=latest)
        with wf_2:
            walk_end = st.date_input("Walk-forward end", value=latest, min_value=earliest, max_value=latest)
        with wf_3:
            walk_top_n = st.slider("Walk-forward picks", min_value=3, max_value=50, value=top_n, step=1)

        if st.button("Run walk-forward backtest", type="primary"):
            if walk_start >= walk_end:
                st.error("Walk-forward start must be before the end date.")
            else:
                periods, curve = walk_forward_backtest(
                    features=features,
                    symbols=selected_symbols,
                    benchmark=benchmark,
                    start_date=walk_start,
                    end_date=walk_end,
                    strategy=strategy,
                    rank_method=rank_method,
                    top_n=walk_top_n,
                    holding_sessions=holding_sessions,
                )
                if periods.empty:
                    st.warning("No completed walk-forward periods were available.")
                else:
                    strategy_total = curve["Stocksy strategy"].iloc[-1] - 1
                    benchmark_total = curve["S&P benchmark"].iloc[-1] - 1
                    walk_cards = [
                        ("Strategy total", format_pct(strategy_total), f"{len(periods):,} periods"),
                        ("S&P total", format_pct(benchmark_total), benchmark),
                        ("Total alpha", format_pct(strategy_total - benchmark_total), "Non-overlapping holds"),
                        ("Average alpha", format_pct(periods["alpha"].mean()), "Per period"),
                    ]
                    render_metric_cards(walk_cards)
                    render_backtest_curve_chart(curve, display_theme)
                    st.dataframe(
                        periods.style.format(
                            {
                                "portfolio_return": "{:.2%}",
                                "benchmark_return": "{:.2%}",
                                "alpha": "{:.2%}",
                            },
                            na_rep="n/a",
                        ),
                        width="stretch",
                        height=320,
                    )

    with tabs[3]:
        st.subheader("Strategy library")
        render_strategy_cards()
        with st.container(border=True):
            st.markdown("**Original algorithm review**")
            st.markdown(
                """
                I have named your original 8-point checklist **Stocksy Momentum Pulse**. It looks for
                positive short-term price slopes, rising volume, a constructive 13/21 EMA relationship,
                a green daily candle, and price above the 13 EMA.

                The rebuild keeps that behavior, but fixes the main research problem: every calculation
                is now anchored to the selected travel date instead of today's date. That makes historical
                ranking and future-return testing possible. The old approach also downloaded data every
                run, used a stale hard-coded universe, did not preserve price history, used raw close-only
                returns, and had no benchmark comparison.
                """
            )
            for strategy_name, content in STRATEGY_DETAILS.items():
                st.markdown(f"**{strategy_display_name(strategy_name)}**")
                st.caption(content["detail"])

    with tabs[4]:
        st.subheader("Database coverage")
        render_metric_cards(
            [
                ("Storage", conn.label.replace("Storage: ", ""), conn.detail),
                ("Database size", database_size_label(conn), "Daily OHLCV rows only"),
                ("Symbols with prices", f"{len(coverage):,}", "Cached history available"),
                ("Price rows", f"{int(coverage['rows'].sum()):,}", "One row per symbol/date"),
            ]
        )
        st.caption(
            "Storage is intentionally compact: cached daily OHLCV and adjusted close are persisted; "
            "strategy features, scores, and backtest curves are recomputed from the cached prices."
        )
        st.dataframe(coverage, width="stretch", height=330)
        st.subheader("Recent updates")
        st.dataframe(latest_update_log(conn), width="stretch", height=260)
        st.caption(
            f"{conn.label}. {conn.detail}. For Streamlit Cloud persistence, set STOCKSY_DATABASE_URL "
            "or DATABASE_URL to a managed PostgreSQL connection string."
        )


if __name__ == "__main__":
    main()
