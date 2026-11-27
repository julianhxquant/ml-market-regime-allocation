"""Portfolio and classification diagnostics, including the deflated Sharpe.

Sharpe, Sortino, and the deflated Sharpe ratio are computed from the same
simple-return series. Annualized Sharpe is the figure reported in the
performance table. The deflated Sharpe ratio uses the per-period Sharpe,
because that is the scale of the Bailey and López de Prado (2014) formula.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import brier_score_loss, roc_auc_score

# Euler-Mascheroni constant used by the expected-maximum Sharpe formula.
_EULER_MASCHERONI = 0.5772156649015329


def annualized_return(returns: pd.Series, annualization: float) -> float:
    """Compound growth rate scaled to a year.

    Parameters
    ----------
    returns : pandas.Series
        Simple net returns.
    annualization : float
        Number of return periods in one year.

    Returns
    -------
    float
        ``(prod (1 + r)) ** (annualization / n) - 1``.
    """
    clean = _clean(returns)
    if clean.empty:
        return float("nan")
    growth = float(np.prod(1.0 + clean.to_numpy()))
    years = clean.size / float(annualization)
    if years <= 0.0 or growth <= 0.0:
        return float("nan")
    return float(growth ** (1.0 / years) - 1.0)


def annualized_volatility(returns: pd.Series, annualization: float) -> float:
    """Sample standard deviation scaled by ``sqrt(annualization)``."""
    clean = _clean(returns)
    if clean.size < 2:
        return float("nan")
    return float(clean.std(ddof=1) * np.sqrt(annualization))


def sharpe_ratio(
    returns: pd.Series,
    annualization: float,
    risk_free_rate: float = 0.0,
) -> float:
    """Annualized Sharpe ratio of simple returns.

    Parameters
    ----------
    returns : pandas.Series
        Simple strategy returns.
    annualization : float
        Periods per year.
    risk_free_rate : float, default 0
        Annualized cash rate, subtracted as ``rate / annualization`` per bar.

    Returns
    -------
    float
        ``mean(excess) / std(excess) * sqrt(annualization)``.
    """
    excess = _excess(returns, annualization, risk_free_rate)
    if excess.size < 2:
        return float("nan")
    deviation = float(excess.std(ddof=1))
    if deviation <= 0.0:
        return float("nan")
    return float(excess.mean() / deviation * np.sqrt(annualization))


def sortino_ratio(
    returns: pd.Series,
    annualization: float,
    risk_free_rate: float = 0.0,
) -> float:
    """Annualized Sortino ratio against a zero excess-return threshold.

    Downside deviation is the square root of the mean squared negative
    excess return, with positive excess returns contributing zeros.
    """
    excess = _excess(returns, annualization, risk_free_rate)
    if excess.size < 2:
        return float("nan")
    downside = np.minimum(excess.to_numpy(), 0.0)
    deviation = float(np.sqrt(np.mean(downside ** 2)))
    if deviation <= 0.0:
        return float("nan")
    return float(excess.mean() / deviation * np.sqrt(annualization))


def max_drawdown(returns: pd.Series) -> float:
    """Largest peak-to-trough loss of the wealth path.

    Returns
    -------
    float
        A non-positive number. ``-0.20`` means a 20 percent drawdown.
    """
    clean = _clean(returns)
    if clean.empty:
        return float("nan")
    wealth = (1.0 + clean).cumprod()
    peak = wealth.cummax()
    drawdown = wealth / peak - 1.0
    return float(drawdown.min())


def calmar_ratio(returns: pd.Series, annualization: float) -> float:
    """Annualized compound return divided by the absolute max drawdown."""
    drawdown = max_drawdown(returns)
    if not np.isfinite(drawdown) or drawdown == 0.0:
        return float("nan")
    return float(annualized_return(returns, annualization) / abs(drawdown))


def average_annual_turnover(turnover: pd.Series, annualization: float) -> float:
    """Mean one-way turnover scaled to a year.

    Parameters
    ----------
    turnover : pandas.Series
        Daily one-way traded notional as a fraction of the book.
    annualization : float
        Periods per year.

    Returns
    -------
    float
        ``mean(turnover) * annualization``.
    """
    clean = _clean(turnover)
    if clean.empty:
        return float("nan")
    return float(clean.mean() * float(annualization))


def brier_score(labels: np.ndarray | pd.Series, probabilities: np.ndarray | pd.Series) -> float:
    """Mean squared error of predicted probabilities.

    Parameters
    ----------
    labels : array-like
        Binary outcomes in ``{0, 1}``.
    probabilities : array-like
        Predicted probabilities of the positive class.

    Returns
    -------
    float
        Brier score on the rows where both inputs are finite.
    """
    y_true, y_prob = _aligned_classification(labels, probabilities)
    if y_true.size == 0:
        return float("nan")
    return float(brier_score_loss(y_true, y_prob))


def roc_auc(labels: np.ndarray | pd.Series, probabilities: np.ndarray | pd.Series) -> float:
    """Area under the receiver operating characteristic.

    Returns NaN when a class is absent, because the curve is then undefined.
    """
    y_true, y_prob = _aligned_classification(labels, probabilities)
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def per_period_sharpe(returns: pd.Series, annualization: float, risk_free_rate: float) -> float:
    """Sharpe ratio in per-period units, the input scale of the DSR.

    Parameters
    ----------
    returns : pandas.Series
        Simple returns.
    annualization : float
        Periods per year. Used only to convert the annual cash rate into
        a per-period cash return.
    risk_free_rate : float
        Annualized cash rate.

    Returns
    -------
    float
        ``mean(excess) / std(excess)`` without the annualization square root.
    """
    excess = _excess(returns, annualization, risk_free_rate)
    if excess.size < 2:
        return float("nan")
    deviation = float(excess.std(ddof=1))
    if deviation <= 0.0:
        return float("nan")
    return float(excess.mean() / deviation)


def expected_maximum_sharpe(trial_sharpes: np.ndarray, n_trials: int) -> float:
    """Selection-bias benchmark ``SR*`` from Bailey and López de Prado (2014).

    Parameters
    ----------
    trial_sharpes : numpy.ndarray
        Per-period Sharpe ratios of the strategies that were actually run.
        Their sample variance estimates ``V[{SR}]``.
    n_trials : int
        Number of trials ``N`` used in the expected-maximum formula. This
        should be the number of configurations examined, not only the
        number of rows in a publication table.

    Returns
    -------
    float
        Expected maximum per-period Sharpe under the null of no skill,
        given ``N`` trials and the cross-sectional variance of the trial
        Sharpes. The value is zero when ``N < 2`` or the variance is zero.
    """
    sharpes = np.asarray(trial_sharpes, dtype=float)
    sharpes = sharpes[np.isfinite(sharpes)]
    if sharpes.size < 2 or int(n_trials) < 2:
        return 0.0
    variance = float(np.var(sharpes, ddof=1))
    if variance <= 0.0:
        return 0.0
    gamma = _EULER_MASCHERONI
    z_one = float(stats.norm.ppf(1.0 - 1.0 / float(n_trials)))
    z_two = float(stats.norm.ppf(1.0 - 1.0 / (float(n_trials) * np.e)))
    return float(np.sqrt(variance) * ((1.0 - gamma) * z_one + gamma * z_two))


def deflated_sharpe_ratio(
    returns: pd.Series,
    trial_sharpes: np.ndarray,
    annualization: float,
    risk_free_rate: float,
    n_trials: int,
) -> float:
    """Probability that the true Sharpe exceeds the multiple-testing hurdle.

    Parameters
    ----------
    returns : pandas.Series
        Simple returns of the strategy being scored.
    trial_sharpes : numpy.ndarray
        Per-period Sharpes of every trial, including this strategy.
    annualization : float
        Periods per year.
    risk_free_rate : float
        Annualized cash rate.
    n_trials : int
        Trial count ``N`` in the expected-maximum Sharpe.

    Returns
    -------
    float
        Deflated Sharpe ratio in ``(0, 1)``, i.e. the probabilistic Sharpe
        ratio evaluated at ``SR*`` rather than at zero.

    Notes
    -----
    With per-period Sharpe ``SR``, sample length ``n``, skewness ``g3``,
    and non-excess kurtosis ``g4``,

    .. math::

        Z = \\frac{(SR - SR^*) \\sqrt{n - 1}}
                 {\\sqrt{1 - g_3 SR + \\frac{g_4 - 1}{4} SR^2}}

    and ``DSR = Phi(Z)``. Kurtosis is the fourth standardized moment
    (3 for a normal sample), not the excess kurtosis.
    """
    excess = _excess(returns, annualization, risk_free_rate)
    if excess.size < 3:
        return float("nan")
    sr_hat = per_period_sharpe(returns, annualization, risk_free_rate)
    sr_star = expected_maximum_sharpe(trial_sharpes, n_trials)
    if not np.isfinite(sr_hat):
        return float("nan")
    values = excess.to_numpy()
    skewness = float(stats.skew(values, bias=False))
    kurtosis = float(stats.kurtosis(values, fisher=False, bias=False))
    inside = 1.0 - skewness * sr_hat + ((kurtosis - 1.0) / 4.0) * sr_hat ** 2
    if inside <= 0.0:
        return float("nan")
    denominator = np.sqrt(inside / (values.size - 1))
    if denominator <= 0.0:
        return float("nan")
    z_score = (sr_hat - sr_star) / denominator
    return float(stats.norm.cdf(z_score))


def performance_table(
    strategies: dict[str, pd.Series],
    turnover: dict[str, pd.Series],
    annualization: float,
    risk_free_rate: float,
    n_trials: int,
) -> pd.DataFrame:
    """Out-of-sample performance rows for every strategy.

    Parameters
    ----------
    strategies : dict
        Name to net simple-return series, already sliced to the evaluation
        window and aligned with each other.
    turnover : dict
        Name to one-way turnover series on the same window.
    annualization : float
        Periods per year.
    risk_free_rate : float
        Annualized cash rate.
    n_trials : int
        Multiple-testing count used in the deflated Sharpe ratio.

    Returns
    -------
    pandas.DataFrame
        One row per strategy. The deflated Sharpe of each row uses the
        cross-section of per-period Sharpes from the whole table.
    """
    per_period = {
        name: per_period_sharpe(series, annualization, risk_free_rate)
        for name, series in strategies.items()
    }
    trial_sharpes = np.array(list(per_period.values()), dtype=float)
    rows: list[dict[str, float | str]] = []
    for name, series in strategies.items():
        rows.append(
            {
                "strategy": name,
                "ann_return": annualized_return(series, annualization),
                "ann_volatility": annualized_volatility(series, annualization),
                "sharpe": sharpe_ratio(series, annualization, risk_free_rate),
                "sortino": sortino_ratio(series, annualization, risk_free_rate),
                "calmar": calmar_ratio(series, annualization),
                "max_drawdown": max_drawdown(series),
                "ann_turnover": average_annual_turnover(
                    turnover.get(name, pd.Series(dtype=float)), annualization
                ),
                "deflated_sharpe": deflated_sharpe_ratio(
                    series, trial_sharpes, annualization, risk_free_rate, n_trials
                ),
            }
        )
    return pd.DataFrame(rows).set_index("strategy")


def classification_table(
    scores: dict[str, pd.Series],
    labels: pd.Series,
) -> pd.DataFrame:
    """Brier score and ROC-AUC for each probability stream.

    Parameters
    ----------
    scores : dict
        Model name to predicted stress probability.
    labels : pandas.Series
        Realized binary label aligned by index with each score.

    Returns
    -------
    pandas.DataFrame
        One row per model.
    """
    rows: list[dict[str, float | str]] = []
    for name, probability in scores.items():
        joined = pd.concat(
            [labels.rename("label"), probability.rename("probability")],
            axis=1,
            join="inner",
        ).dropna()
        rows.append(
            {
                "model": name,
                "brier": brier_score(joined["label"], joined["probability"]),
                "roc_auc": roc_auc(joined["label"], joined["probability"]),
                "n_obs": int(len(joined)),
            }
        )
    return pd.DataFrame(rows).set_index("model")


def _clean(series: pd.Series) -> pd.Series:
    """Drop non-finite returns."""
    values = pd.Series(series, copy=False).astype(float)
    return values[np.isfinite(values.to_numpy())]


def _excess(returns: pd.Series, annualization: float, risk_free_rate: float) -> pd.Series:
    """Simple returns minus the per-period cash rate."""
    clean = _clean(returns)
    cash = float(risk_free_rate) / float(annualization)
    return clean - cash


def _aligned_classification(
    labels: np.ndarray | pd.Series,
    probabilities: np.ndarray | pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Finite pairs clipped to the unit interval on the probability side."""
    y_true = np.asarray(labels, dtype=float)
    y_prob = np.asarray(probabilities, dtype=float)
    if y_true.shape[0] != y_prob.shape[0]:
        raise ValueError("labels and probabilities must have the same length.")
    mask = np.isfinite(y_true) & np.isfinite(y_prob)
    return y_true[mask], np.clip(y_prob[mask], 0.0, 1.0)
