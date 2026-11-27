"""Map a stress probability into lagged, cost-adjusted portfolio weights.

The probability known at the close of session ``t`` sets the target
book traded at that close. That book earns the simple return of session
``t + 1``. Transaction costs are charged on the one-way turnover of the
rebalance, including the drift of the previous book through the session
that just ended.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd


def blend_stress_weights(
    stress_probability: pd.Series,
    assets: list[str],
    low_stress_weights: Mapping[str, float],
    high_stress_weights: Mapping[str, float],
) -> pd.DataFrame:
    """Linearly mix the low-stress and high-stress books.

    Parameters
    ----------
    stress_probability : pandas.Series
        ``p_t`` in ``[0, 1]``, known at the close of the index date.
    assets : list of str
        Portfolio columns, in output order.
    low_stress_weights, high_stress_weights : mapping
        Fully invested target books. Each must sum to one.

    Returns
    -------
    pandas.DataFrame
        Target weights indexed like ``stress_probability``. Row ``t`` is
        the book chosen at the close of ``t`` and sums to one.

    Notes
    -----
    ``w(p) = (1 - p) w_low + p w_high``. As ``p`` rises, the equity
    sleeve shrinks and the duration and gold sleeves grow, provided the
    configured books are built that way.
    """
    _assert_budget(low_stress_weights, assets, "low_stress_weights")
    _assert_budget(high_stress_weights, assets, "high_stress_weights")
    probability = pd.Series(stress_probability, copy=False).astype(float).clip(0.0, 1.0)
    rows = {}
    for asset in assets:
        low = float(low_stress_weights[asset])
        high = float(high_stress_weights[asset])
        rows[asset] = (1.0 - probability) * low + probability * high
    weights = pd.DataFrame(rows, index=probability.index)
    weights.index.name = stress_probability.index.name
    totals = weights.sum(axis=1).replace(0.0, np.nan)
    weights = weights.div(totals, axis=0)
    return weights


def constant_weights(
    index: pd.Index,
    assets: list[str],
    weights: Mapping[str, float],
) -> pd.DataFrame:
    """Repeat a static book on every date.

    Parameters
    ----------
    index : pandas.Index
        Trading calendar.
    assets : list of str
        Column order.
    weights : mapping
        Static mix, summing to one across ``assets``.

    Returns
    -------
    pandas.DataFrame
        Constant target weights.
    """
    _assert_budget(weights, assets, "static weights")
    frame = pd.DataFrame(
        {asset: float(weights[asset]) for asset in assets},
        index=index,
    )
    frame.index.name = index.name
    return frame


def lag_weights(target_weights: pd.DataFrame) -> pd.DataFrame:
    """Shift target weights by one trading row.

    Parameters
    ----------
    target_weights : pandas.DataFrame
        Books known at each close.

    Returns
    -------
    pandas.DataFrame
        Book held while the return of this row is earned. Row ``t`` equals
        the target of row ``t - 1``. The first row is missing because no
        prior close has set a position.
    """
    lagged = target_weights.shift(1)
    lagged.index.name = target_weights.index.name
    return lagged


def run_allocation(
    target_weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    transaction_cost_bps: float,
    rebalance: bool = True,
) -> pd.DataFrame:
    """Backtest lagged targets with turnover costs.

    Parameters
    ----------
    target_weights : pandas.DataFrame
        Close-``t`` target books. They are lagged internally by one row
        before they multiply returns.
    asset_returns : pandas.DataFrame
        Simple close-to-close returns for the same assets and calendar.
    transaction_cost_bps : float
        One-way cost in basis points, applied to traded notional.
    rebalance : bool, default True
        When True, the book is reset to the new target at each close and
        drift turnover is charged. When False, the strategy buys the first
        target and then holds the drifted mix (buy and hold).

    Returns
    -------
    pandas.DataFrame
        ``gross_return``, ``net_return``, ``turnover``, ``cost``, and the
        lagged holdings prefixed with ``w_``.

    Notes
    -----
    The gross return on date ``t`` is ``w_{t-1} · r_t``. The cost subtracted
    on that date has two pieces: the deployment cost of moving from cash
    into ``w_{t-1}`` when ``t-1`` is the first target, and, if rebalancing,
    the one-way turnover from the drifted holdings into the new close-``t``
    target. One-way turnover between two fully invested long-only books is
    half the L1 distance. Deployment from cash trades the full notional.
    """
    assets = list(target_weights.columns)
    missing = [asset for asset in assets if asset not in asset_returns.columns]
    if missing:
        raise KeyError(f"asset_returns is missing {missing}.")
    returns = asset_returns.loc[target_weights.index, assets].astype(float)
    targets = target_weights.astype(float)
    held = lag_weights(targets)
    gross = (held * returns).sum(axis=1, min_count=1)

    cost_rate = float(transaction_cost_bps) / 10000.0
    turnover = pd.Series(np.nan, index=targets.index, dtype=float)
    valid_held = held.notna().all(axis=1) & returns.notna().all(axis=1) & gross.notna()
    if rebalance:
        growth = 1.0 + gross
        drifted = held.mul(1.0 + returns).div(growth.replace(0.0, np.nan), axis=0)
        rebalance_turnover = 0.5 * (targets - drifted).abs().sum(axis=1)
        turnover.loc[valid_held] = rebalance_turnover.loc[valid_held]
    else:
        turnover.loc[valid_held] = 0.0

    first_held = valid_held.to_numpy().nonzero()[0]
    if first_held.size:
        position = int(first_held[0])
        entry_notional = float(held.iloc[position].abs().sum())
        previous = 0.0 if np.isnan(turnover.iloc[position]) else float(turnover.iloc[position])
        turnover.iloc[position] = previous + entry_notional

    cost = turnover * cost_rate
    net = gross - cost
    output = pd.DataFrame(
        {
            "gross_return": gross,
            "turnover": turnover,
            "cost": cost,
            "net_return": net,
        },
        index=targets.index,
    )
    for asset in assets:
        output[f"w_{asset}"] = held[asset]
    output.index.name = targets.index.name
    return output


def _assert_budget(weights: Mapping[str, float], assets: list[str], name: str) -> None:
    """Reject a book that is not fully invested across the asset list."""
    missing = [asset for asset in assets if asset not in weights]
    if missing:
        raise KeyError(f"{name} is missing {missing}.")
    total = float(sum(float(weights[asset]) for asset in assets))
    if abs(total - 1.0) > 1e-8:
        raise ValueError(f"{name} must sum to 1. Found {total:.6f}.")
