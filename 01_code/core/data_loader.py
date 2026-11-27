"""Download, align, and cache daily market data.

Prices are written under ``00_data/raw`` and the aligned panel under
``00_data/processed``. Paths are resolved from this file so the pipeline
does not depend on the process working directory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import yaml

_OHLCV_FIELDS: tuple[str, ...] = ("Open", "High", "Low", "Close", "Volume")


def project_root() -> Path:
    """Return the repository root (two levels above ``core``).

    Returns
    -------
    pathlib.Path
        Directory that contains ``01_code``, ``00_data``, and ``04_guide``.
    """
    return Path(__file__).resolve().parents[2]


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load the research configuration.

    Parameters
    ----------
    config_path : pathlib.Path, optional
        Explicit path to a YAML file. Defaults to ``01_code/config.yaml``
        under the repository root.

    Returns
    -------
    dict
        Nested configuration mapping.
    """
    path = config_path or (project_root() / "01_code" / "config.yaml")
    with Path(path).open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Configuration at {path} must be a mapping.")
    return loaded


def require(config: Mapping[str, Any], *keys: str) -> Any:
    """Walk a nested mapping and raise if a key is missing.

    Parameters
    ----------
    config : mapping
        Nested configuration.
    *keys : str
        Path of keys, from the outside in.

    Returns
    -------
    object
        Value stored at that path.
    """
    node: Any = config
    traversed: list[str] = []
    for key in keys:
        traversed.append(key)
        if not isinstance(node, Mapping) or key not in node:
            joined = ".".join(traversed)
            raise KeyError(f"Missing configuration key: {joined}")
        node = node[key]
    return node


def ticker_key(ticker: str) -> str:
    """Convert a vendor symbol to a filesystem- and column-safe key.

    Parameters
    ----------
    ticker : str
        Symbol such as ``SPY`` or ``^VIX``.

    Returns
    -------
    str
        Key without ``^`` or path separators.
    """
    return ticker.replace("^", "").replace("/", "_").replace("\\", "_")


def _all_tickers(config: Mapping[str, Any]) -> list[str]:
    """Unique download list, preserving first-seen order."""
    ordered: list[str] = []
    groups = (
        require(config, "data", "portfolio_assets"),
        require(config, "data", "risk_indicators"),
    )
    for group in groups:
        for ticker in group:
            if ticker not in ordered:
                ordered.append(str(ticker))
    return ordered


def _flatten_download(raw: pd.DataFrame, tickers: list[str]) -> dict[str, pd.DataFrame]:
    """Split a yfinance frame into one OHLCV frame per ticker.

    Parameters
    ----------
    raw : pandas.DataFrame
        Frame returned by ``yfinance.download``.
    tickers : list of str
        Symbols that were requested.

    Returns
    -------
    dict
        Mapping of ticker symbol to a column-normalized OHLCV frame.
    """
    frames: dict[str, pd.DataFrame] = {}
    if raw.empty:
        return frames

    columns = raw.columns
    multi = isinstance(columns, pd.MultiIndex)
    if multi:
        level0 = {str(value) for value in columns.get_level_values(0)}
        field_on_top = "Close" in level0 or "Adj Close" in level0
    else:
        field_on_top = False

    for ticker in tickers:
        if not multi:
            frame = raw.copy()
        elif field_on_top:
            if ticker not in columns.get_level_values(1):
                continue
            frame = raw.xs(ticker, axis=1, level=1).copy()
        else:
            if ticker not in columns.get_level_values(0):
                continue
            frame = raw[ticker].copy()
        frame = _normalize_fields(frame)
        if "Close" in frame.columns:
            frames[ticker] = frame
    return frames


def _normalize_fields(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep a stable OHLCV schema and drop timezone from the index."""
    renamed = frame.copy()
    canonical = {
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "adj close": "Adj Close",
        "volume": "Volume",
    }
    renamed.columns = [
        canonical.get(str(column).strip().lower(), str(column).strip())
        for column in renamed.columns
    ]
    if "Adj Close" in renamed.columns and "Close" not in renamed.columns:
        renamed = renamed.rename(columns={"Adj Close": "Close"})
    keep = [field for field in _OHLCV_FIELDS if field in renamed.columns]
    renamed = renamed.loc[:, keep]
    renamed.index = pd.to_datetime(renamed.index)
    if getattr(renamed.index, "tz", None) is not None:
        renamed.index = renamed.index.tz_localize(None)
    renamed.index.name = "Date"
    renamed = renamed.sort_index()
    renamed = renamed[~renamed.index.duplicated(keep="last")]
    return renamed


def _download_tickers(
    tickers: list[str],
    start: str,
    end: str,
    auto_adjust: bool,
) -> dict[str, pd.DataFrame]:
    """Download daily bars. ``end`` is exclusive, matching yfinance."""
    import yfinance as yf

    raw = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=auto_adjust,
        progress=False,
        group_by="column",
        threads=True,
    )
    if not isinstance(raw, pd.DataFrame):
        raise RuntimeError("yfinance did not return a DataFrame.")
    frames = _flatten_download(raw, tickers)
    missing = [ticker for ticker in tickers if ticker not in frames]
    if missing:
        raise RuntimeError(f"yfinance returned no Close column for: {missing}")
    return frames


def _read_raw_cache(raw_dir: Path, tickers: list[str]) -> dict[str, pd.DataFrame] | None:
    """Load cached raw files, or return None if any symbol is missing."""
    frames: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        path = raw_dir / f"{ticker_key(ticker)}.csv"
        if not path.exists():
            return None
        frame = pd.read_csv(path, index_col=0, parse_dates=True)
        frames[ticker] = _normalize_fields(frame)
    return frames


def _write_raw_cache(raw_dir: Path, frames: Mapping[str, pd.DataFrame]) -> None:
    """Persist one CSV per symbol."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for ticker, frame in frames.items():
        path = raw_dir / f"{ticker_key(ticker)}.csv"
        frame.to_csv(path, index=True)


def align_panel(frames: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Inner-join symbols onto the dates where every Close is observed.

    No forward fill is applied. A date enters the panel only when every
    requested series already printed a close, so the calendar is not
    completed with invented prices.

    Parameters
    ----------
    frames : mapping
        Ticker to OHLCV frame.

    Returns
    -------
    pandas.DataFrame
        Wide frame with columns ``{KEY}_{Field}`` and a daily ``Date`` index.
    """
    if not frames:
        raise ValueError("Cannot align an empty set of market frames.")

    closes = []
    for ticker, frame in frames.items():
        if "Close" not in frame.columns:
            raise ValueError(f"{ticker} has no Close column.")
        series = frame["Close"].rename(ticker)
        closes.append(series)
    close_panel = pd.concat(closes, axis=1, join="inner").sort_index()
    close_panel = close_panel.dropna(how="any")
    if close_panel.empty:
        raise RuntimeError("Alignment produced an empty calendar.")

    pieces: list[pd.DataFrame] = []
    calendar = close_panel.index
    for ticker, frame in frames.items():
        aligned = frame.reindex(calendar)
        aligned.columns = [f"{ticker_key(ticker)}_{field}" for field in aligned.columns]
        pieces.append(aligned)
    panel = pd.concat(pieces, axis=1).sort_index()
    panel.index.name = "Date"
    return panel


def load_market_panel(
    config: Mapping[str, Any],
    root: Path | None = None,
) -> pd.DataFrame:
    """Return the aligned OHLCV panel, downloading it if needed.

    Parameters
    ----------
    config : mapping
        Repository configuration.
    root : pathlib.Path, optional
        Repository root. Defaults to :func:`project_root`.

    Returns
    -------
    pandas.DataFrame
        Aligned panel saved to ``00_data/processed/aligned_ohlcv.csv``.
    """
    root = root or project_root()
    raw_dir = root / "00_data" / "raw"
    processed_path = root / "00_data" / "processed" / "aligned_ohlcv.csv"
    processed_path.parent.mkdir(parents=True, exist_ok=True)

    tickers = _all_tickers(config)
    force = bool(require(config, "data", "force_refresh"))
    frames = None if force else _read_raw_cache(raw_dir, tickers)
    if frames is None:
        start = str(require(config, "data", "history_start"))
        end_inclusive = pd.Timestamp(require(config, "data", "oos_end"))
        end_exclusive = (end_inclusive + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        auto_adjust = bool(require(config, "data", "auto_adjust"))
        frames = _download_tickers(tickers, start, end_exclusive, auto_adjust)
        _write_raw_cache(raw_dir, frames)

    panel = align_panel(frames)
    panel.to_csv(processed_path, index=True)
    return panel


def close_frame(panel: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Extract adjusted closes keyed by the safe ticker name.

    Parameters
    ----------
    panel : pandas.DataFrame
        Wide aligned panel from :func:`load_market_panel`.
    tickers : list of str
        Vendor symbols.

    Returns
    -------
    pandas.DataFrame
        Columns are :func:`ticker_key` values.
    """
    data: dict[str, pd.Series] = {}
    for ticker in tickers:
        column = f"{ticker_key(ticker)}_Close"
        if column not in panel.columns:
            raise KeyError(f"Aligned panel is missing {column}.")
        data[ticker_key(ticker)] = panel[column]
    frame = pd.DataFrame(data, index=panel.index)
    frame.index.name = "Date"
    return frame


def field_frame(panel: pd.DataFrame, ticker: str, field: str) -> pd.Series:
    """Return one OHLCV field for one symbol.

    Parameters
    ----------
    panel : pandas.DataFrame
        Wide aligned panel.
    ticker : str
        Vendor symbol.
    field : str
        One of Open, High, Low, Close, Volume.

    Returns
    -------
    pandas.Series
        Field indexed by ``Date``.
    """
    column = f"{ticker_key(ticker)}_{field}"
    if column not in panel.columns:
        raise KeyError(f"Aligned panel is missing {column}.")
    series = panel[column].copy()
    series.name = ticker_key(ticker)
    return series
