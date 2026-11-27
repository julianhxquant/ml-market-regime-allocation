"""Leakage and timing tests for the regime-allocation library.

The three contracts under test are the purged splitter, the forward-only
HMM filter, and the one-bar lag of portfolio weights. A fourth test checks
that feature rows do not move when future prices move.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from core.dynamic_allocator import blend_stress_weights, run_allocation
from core.feature_engineering import build_feature_frame, feature_column_names
from core.purged_cv import PurgedKFold
from core.regime_models import CausalGaussianHMM


def test_purged_kfold_drops_overlaps_and_embargo() -> None:
    """Training indices exclude overlapping labels and the embargo bars.

    The expected mask is rebuilt in the test from the closed-interval
    overlap rule and ``floor(T * embargo_pct)``. It is not delegated to
    the implementation under test.
    """
    n_samples = 40
    horizon = 4
    embargo_pct = 0.05
    embargo = int(np.floor(n_samples * embargo_pct))
    pred_times = np.arange(n_samples)
    eval_times = pred_times + horizon
    splitter = PurgedKFold(
        n_splits=5,
        embargo_pct=embargo_pct,
        pred_times=pred_times,
        eval_times=eval_times,
    )
    features = np.zeros((n_samples, 2))
    seen_folds = 0
    for train_idx, test_idx in splitter.split(features):
        seen_folds += 1
        test_idx = np.asarray(test_idx)
        last = int(test_idx.max())
        embargo_idx = np.arange(last + 1, min(n_samples, last + 1 + embargo))
        expected: list[int] = []
        for position in range(n_samples):
            if position in set(test_idx.tolist()):
                continue
            overlaps = False
            for test_position in test_idx:
                starts_before_end = pred_times[position] <= eval_times[test_position]
                ends_after_start = eval_times[position] >= pred_times[test_position]
                if starts_before_end and ends_after_start:
                    overlaps = True
                    break
            if overlaps or position in set(embargo_idx.tolist()):
                continue
            expected.append(position)
        assert np.array_equal(train_idx, np.asarray(expected, dtype=int))
        assert np.intersect1d(train_idx, test_idx).size == 0
        assert np.intersect1d(train_idx, embargo_idx).size == 0
        # A label that starts before the fold and ends inside it must go.
        pre_test = int(test_idx.min()) - 1
        if pre_test >= 0 and eval_times[pre_test] >= pred_times[test_idx.min()]:
            assert pre_test not in set(train_idx.tolist())
    assert seen_folds == 5


def test_hmm_filter_ignores_future_observations() -> None:
    """Filtered probabilities at t are invariant to observations after t.

    The same fitted parameters are reused. One path is truncated, and
    another path keeps the prefix and replaces the suffix. Both must match
    the original filter on the untouched prefix. State variances are sorted
    so state 0 is the low-volatility state.
    """
    rng = np.random.default_rng(7)
    quiet = rng.normal(loc=0.0, scale=0.3, size=(40, 2))
    loud = rng.normal(loc=0.0, scale=1.4, size=(40, 2))
    features = np.vstack([quiet, loud])
    model = CausalGaussianHMM(
        n_regimes=2,
        covariance_type="diag",
        n_iter=80,
        tol=1e-4,
        min_covar=1e-3,
        random_state=7,
    )
    model.fit(features)
    covars = np.asarray(model.model_.covars_, dtype=float)
    if covars.ndim == 3:
        variances = np.trace(covars, axis1=1, axis2=2)
    else:
        variances = np.sum(covars, axis=1)
    assert np.all(np.diff(variances) >= -1e-10)

    full = model.filter_proba(features)
    prefix = 30
    truncated = model.filter_proba(features[:prefix])
    np.testing.assert_allclose(full[:prefix], truncated, rtol=1e-6, atol=1e-8)

    altered = features.copy()
    # The original suffix is already the loud regime, so a further shock
    # stays saturated. Replace it with a quiet path instead.
    altered[prefix + 5 :] = rng.normal(loc=0.0, scale=0.05, size=altered[prefix + 5 :].shape)
    filtered_altered = model.filter_proba(altered)
    np.testing.assert_allclose(full[:prefix], filtered_altered[:prefix], rtol=1e-6, atol=1e-8)
    assert not np.allclose(full[-1], filtered_altered[-1], atol=1e-3)
    np.testing.assert_allclose(full.sum(axis=1), np.ones(len(full)), atol=1e-8)


def test_weights_sum_to_one_and_lag_one_bar() -> None:
    """Target books sum to one and the held book is the previous target."""
    index = pd.bdate_range("2021-01-04", periods=6)
    probability = pd.Series([0.0, 0.2, 0.8, 0.8, 0.1, 0.4], index=index)
    assets = ["SPY", "TLT", "GLD"]
    low = {"SPY": 0.70, "TLT": 0.20, "GLD": 0.10}
    high = {"SPY": 0.10, "TLT": 0.55, "GLD": 0.35}
    targets = blend_stress_weights(probability, assets, low, high)
    assert np.allclose(targets.sum(axis=1).to_numpy(), 1.0)

    returns = pd.DataFrame(
        {
            "SPY": [0.01, -0.02, 0.00, 0.03, -0.01, 0.02],
            "TLT": [0.00, 0.01, 0.01, -0.01, 0.00, -0.02],
            "GLD": [0.002, -0.004, 0.006, 0.001, 0.008, -0.003],
        },
        index=index,
    )
    backtest = run_allocation(targets, returns, transaction_cost_bps=5.0, rebalance=True)
    held = backtest[["w_SPY", "w_TLT", "w_GLD"]]
    sums = held.dropna().sum(axis=1)
    assert np.allclose(sums.to_numpy(), 1.0)
    for location in range(1, len(index)):
        today = index[location]
        yesterday = index[location - 1]
        np.testing.assert_allclose(
            held.loc[today].to_numpy(dtype=float),
            targets.loc[yesterday].to_numpy(dtype=float),
        )
    # A new signal at the close of `today` must not change the book that
    # earned today's return.
    shocked = probability.copy()
    shocked.iloc[2] = 0.0
    shocked_targets = blend_stress_weights(shocked, assets, low, high)
    shocked_backtest = run_allocation(shocked_targets, returns, 5.0, rebalance=True)
    np.testing.assert_allclose(
        shocked_backtest.loc[index[2], ["w_SPY", "w_TLT", "w_GLD"]].to_numpy(dtype=float),
        backtest.loc[index[2], ["w_SPY", "w_TLT", "w_GLD"]].to_numpy(dtype=float),
    )
    assert not np.allclose(
        shocked_backtest.loc[index[3], ["w_SPY", "w_TLT", "w_GLD"]].to_numpy(dtype=float),
        backtest.loc[index[3], ["w_SPY", "w_TLT", "w_GLD"]].to_numpy(dtype=float),
    )


def test_features_ignore_future_prices_and_labels_do_not() -> None:
    """A shock after date t leaves features at t unchanged and moves the label."""
    config = _small_feature_config()
    panel = _synthetic_panel(90, seed=3)
    original = build_feature_frame(panel, config)
    columns = feature_column_names(original)
    horizon = int(config["features"]["forward_horizon_days"])
    annualization = float(config["project"]["annualization_factor"])
    position = 40
    equity_return = np.log(panel["SPY_Close"]).diff()
    manual_future = equity_return.iloc[position + 1 : position + 1 + horizon]
    expected_vol = float(manual_future.std(ddof=1) * np.sqrt(annualization))
    assert np.isclose(original["forward_rv_ann"].iloc[position], expected_vol)

    shocked = panel.copy()
    future = shocked.index[position + 1 :]
    for column in shocked.columns:
        if column.endswith(("_Open", "_High", "_Low", "_Close")):
            shocked.loc[future, column] = shocked.loc[future, column] * 1.35
    revised = build_feature_frame(shocked, config)
    pd.testing.assert_series_equal(
        original.iloc[position][columns],
        revised.iloc[position][columns],
        check_names=False,
    )
    assert not np.isclose(
        original["forward_rv_ann"].iloc[position],
        revised["forward_rv_ann"].iloc[position],
    )


def _small_feature_config() -> dict:
    """Short windows so a synthetic path can fill every feature."""
    return {
        "project": {"annualization_factor": 252},
        "data": {
            "equity_ticker": "SPY",
            "bond_ticker": "TLT",
            "credit_high_yield": "HYG",
            "credit_investment_grade": "LQD",
            "vix_ticker": "VIX",
            "vix3m_ticker": "VIX3M",
            "portfolio_assets": ["SPY", "TLT", "GLD"],
        },
        "features": {
            "realized_vol_windows": [5],
            "range_vol_window": 5,
            "vix_zscore_window": 5,
            "credit_momentum_window": 5,
            "correlation_windows": [5],
            "momentum_windows": [5],
            "forward_horizon_days": 4,
            "trailing_vol_window": 5,
            "stress_threshold_lookback": 10,
            "stress_quantile": 0.80,
        },
    }


def _synthetic_panel(n_obs: int, seed: int) -> pd.DataFrame:
    """Positive OHLC paths with a shared business-day index."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2016-01-04", periods=n_obs)
    columns: dict[str, pd.Series] = {}
    starts = {
        "SPY": 100.0,
        "TLT": 80.0,
        "GLD": 50.0,
        "HYG": 40.0,
        "LQD": 60.0,
        "VIX": 18.0,
        "VIX3M": 20.0,
    }
    for name, start in starts.items():
        shock = rng.normal(0.0004, 0.01, size=n_obs)
        close = start * np.exp(np.cumsum(shock))
        if name.startswith("VIX"):
            close = np.clip(close, 9.0, None)
        open_ = np.r_[close[0], close[:-1]]
        high = np.maximum(open_, close) * 1.01
        low = np.minimum(open_, close) * 0.99
        columns[f"{name}_Open"] = pd.Series(open_, index=index)
        columns[f"{name}_High"] = pd.Series(high, index=index)
        columns[f"{name}_Low"] = pd.Series(low, index=index)
        columns[f"{name}_Close"] = pd.Series(close, index=index)
        columns[f"{name}_Volume"] = pd.Series(1_000_000.0, index=index)
    panel = pd.DataFrame(columns, index=index)
    panel.index.name = "Date"
    return panel
