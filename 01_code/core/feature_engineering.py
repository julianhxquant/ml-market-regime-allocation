"""Stationary features and forward stress labels.

Every feature on date ``t`` is a function of prices on ``t`` and earlier
dates only. The supervised label uses the subsequent
``forward_horizon_days`` realized volatility and is stored with the close
time ``t1`` at which that label becomes known. Label columns must never
be passed to a model as inputs.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from core.data_loader import field_frame, require, ticker_key


def feature_column_names(frame: pd.DataFrame) -> list[str]:
    """List model inputs, excluding labels, clocks, and diagnostics.

    Parameters
    ----------
    frame : pandas.DataFrame
        Output of :func:`build_feature_frame`.

    Returns
    -------
    list of str
        Columns that are known at the close of each row's date.
    """
    blocked = {
        "label",
        "label_t0",
        "label_t1",
        "forward_rv_ann",
        "stress_threshold",
    }
    return [column for column in frame.columns if column not in blocked]


def build_feature_frame(
    panel: pd.DataFrame,
    config: Mapping[str, Any],
) -> pd.DataFrame:
    """Build the causal feature matrix and the forward stress label.

    Parameters
    ----------
    panel : pandas.DataFrame
        Aligned OHLCV panel from the data loader.
    config : mapping
        Repository configuration.

    Returns
    -------
    pandas.DataFrame
        Features, ``label``, ``label_t0``, ``label_t1``, and the forward
        volatility used only as a label ingredient.

    Notes
    -----
    Realized-volatility, range, correlation, and momentum windows are
    trailing. Pandas rolling windows are right-aligned and are never
    centered. The label at ``t`` is realized only at ``label_t1``, which
    is ``forward_horizon_days`` trading sessions after ``t``.
    """
    annualization = float(require(config, "project", "annualization_factor"))
    equity = str(require(config, "data", "equity_ticker"))
    bond = str(require(config, "data", "bond_ticker"))
    high_yield = str(require(config, "data", "credit_high_yield"))
    investment_grade = str(require(config, "data", "credit_investment_grade"))
    vix_ticker = str(require(config, "data", "vix_ticker"))
    vix3m_ticker = str(require(config, "data", "vix3m_ticker"))
    portfolio = [str(ticker) for ticker in require(config, "data", "portfolio_assets")]

    closes = _close_map(panel, portfolio + [high_yield, investment_grade, vix_ticker, vix3m_ticker])
    equity_key = ticker_key(equity)
    log_prices = np.log(closes.where(closes > 0.0))
    log_returns = log_prices.diff()

    features = pd.DataFrame(index=panel.index)
    features.index.name = "Date"
    features["spy_log_return"] = log_returns[equity_key]

    for window in require(config, "features", "realized_vol_windows"):
        width = int(window)
        rolling_std = log_returns[equity_key].rolling(width, min_periods=width).std(ddof=1)
        features[f"rv_{width}"] = rolling_std * np.sqrt(annualization)

    range_window = int(require(config, "features", "range_vol_window"))
    features[f"parkinson_{range_window}"] = _parkinson(
        panel, equity, range_window, annualization
    )
    features[f"garman_klass_{range_window}"] = _garman_klass(
        panel, equity, range_window, annualization
    )

    vix = closes[ticker_key(vix_ticker)]
    vix3m = closes[ticker_key(vix3m_ticker)]
    features["vix_term_slope"] = vix / vix3m.replace(0.0, np.nan)
    z_window = int(require(config, "features", "vix_zscore_window"))
    vix_mean = vix.rolling(z_window, min_periods=z_window).mean()
    vix_std = vix.rolling(z_window, min_periods=z_window).std(ddof=1)
    features[f"vix_zscore_{z_window}"] = (vix - vix_mean) / vix_std.replace(0.0, np.nan)

    credit_spread = log_returns[ticker_key(high_yield)] - log_returns[ticker_key(investment_grade)]
    features["credit_return_spread"] = credit_spread
    credit_window = int(require(config, "features", "credit_momentum_window"))
    features[f"credit_momentum_{credit_window}"] = credit_spread.rolling(
        credit_window, min_periods=credit_window
    ).sum()

    equity_returns = log_returns[equity_key]
    bond_returns = log_returns[ticker_key(bond)]
    for window in require(config, "features", "correlation_windows"):
        width = int(window)
        features[f"eq_bond_corr_{width}"] = equity_returns.rolling(
            width, min_periods=width
        ).corr(bond_returns)

    for window in require(config, "features", "momentum_windows"):
        width = int(window)
        trailing = log_prices.diff(width)
        for ticker in portfolio:
            features[f"mom_{ticker_key(ticker)}_{width}"] = trailing[ticker_key(ticker)]

    horizon = int(require(config, "features", "forward_horizon_days"))
    forward_rv = _forward_realized_vol(log_returns[equity_key], horizon, annualization)
    trailing_window = int(require(config, "features", "trailing_vol_window"))
    lookback = int(require(config, "features", "stress_threshold_lookback"))
    quantile = float(require(config, "features", "stress_quantile"))
    trailing_rv = log_returns[equity_key].rolling(
        trailing_window, min_periods=trailing_window
    ).std(ddof=1) * np.sqrt(annualization)
    threshold = trailing_rv.rolling(lookback, min_periods=lookback).quantile(quantile)

    label = pd.Series(np.nan, index=panel.index, dtype="float64")
    comparable = forward_rv.notna() & threshold.notna()
    label.loc[comparable] = (forward_rv.loc[comparable] > threshold.loc[comparable]).astype(float)

    features["forward_rv_ann"] = forward_rv
    features["stress_threshold"] = threshold
    features["label"] = label
    features["label_t0"] = features.index
    features["label_t1"] = _label_end_times(features.index, horizon)
    return features


def _close_map(panel: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Close matrix keyed by safe ticker names."""
    data = {ticker_key(ticker): field_frame(panel, ticker, "Close") for ticker in tickers}
    frame = pd.DataFrame(data, index=panel.index)
    frame.index.name = "Date"
    return frame


def _parkinson(
    panel: pd.DataFrame,
    ticker: str,
    window: int,
    annualization: float,
) -> pd.Series:
    """Annualized Parkinson range volatility from a trailing window.

    The daily estimator is ``(ln(H/L))^2 / (4 ln 2)``. The window mean of
    that variance is annualized and then square-rooted. High and low on
    date ``t`` are known at the close of ``t``.
    """
    high = field_frame(panel, ticker, "High")
    low = field_frame(panel, ticker, "Low")
    valid = (high > 0.0) & (low > 0.0) & (high >= low)
    log_range = np.log((high / low).where(valid))
    daily_variance = (log_range ** 2) / (4.0 * np.log(2.0))
    mean_variance = daily_variance.rolling(window, min_periods=window).mean()
    volatility = np.sqrt(mean_variance.clip(lower=0.0) * annualization)
    volatility.name = f"parkinson_{window}"
    return volatility


def _garman_klass(
    panel: pd.DataFrame,
    ticker: str,
    window: int,
    annualization: float,
) -> pd.Series:
    """Annualized Garman-Klass volatility from a trailing window.

    Daily variance is ``0.5 (ln(H/L))^2 - (2 ln 2 - 1) (ln(C/O))^2``.
    Negative numerical values are clipped before the square root.
    """
    high = field_frame(panel, ticker, "High")
    low = field_frame(panel, ticker, "Low")
    close = field_frame(panel, ticker, "Close")
    open_ = field_frame(panel, ticker, "Open")
    valid = (high > 0.0) & (low > 0.0) & (close > 0.0) & (open_ > 0.0) & (high >= low)
    log_hl = np.log((high / low).where(valid))
    log_co = np.log((close / open_).where(valid))
    daily_variance = 0.5 * log_hl ** 2 - (2.0 * np.log(2.0) - 1.0) * log_co ** 2
    mean_variance = daily_variance.rolling(window, min_periods=window).mean()
    volatility = np.sqrt(mean_variance.clip(lower=0.0) * annualization)
    volatility.name = f"garman_klass_{window}"
    return volatility


def _forward_realized_vol(
    log_returns: pd.Series,
    horizon: int,
    annualization: float,
) -> pd.Series:
    """Annualized volatility of the next ``horizon`` log returns.

    The value stored on date ``t`` uses returns on the next ``horizon``
    sessions and is therefore a label, not a feature. It is implemented
    as a trailing rolling standard deviation shifted backward by
    ``horizon`` rows, which places the completed window on its start date.
    """
    if horizon < 1:
        raise ValueError("forward horizon must be at least 1.")
    trailing = log_returns.rolling(horizon, min_periods=horizon).std(ddof=1)
    forward = trailing.shift(-horizon) * np.sqrt(annualization)
    forward.name = "forward_rv_ann"
    return forward


def _label_end_times(index: pd.Index, horizon: int) -> pd.Series:
    """Close time at which the forward label is fully observed.

    The return that ends on session ``i + horizon`` is known at that
    close, so ``t1`` for row ``i`` is ``index[i + horizon]``.
    """
    positions = np.arange(len(index))
    end_positions = positions + horizon
    end_times = pd.Series(pd.NaT, index=index)
    valid = end_positions < len(index)
    end_times.iloc[np.flatnonzero(valid)] = index[end_positions[valid]]
    end_times.name = "label_t1"
    return end_times


def simple_asset_returns(panel: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Close-to-close simple returns known at the close of each date.

    Parameters
    ----------
    panel : pandas.DataFrame
        Aligned OHLCV panel.
    tickers : list of str
        Portfolio symbols.

    Returns
    -------
    pandas.DataFrame
        Simple returns keyed by safe ticker names. The first row is NaN
        because it has no prior close.
    """
    data: dict[str, pd.Series] = {}
    for ticker in tickers:
        close = field_frame(panel, ticker, "Close")
        data[ticker_key(ticker)] = close.pct_change()
    frame = pd.DataFrame(data, index=panel.index)
    frame.index.name = "Date"
    return frame
