"""Causal HMM filtering and a purged LightGBM stress classifier.

The HMM block reports ``P(S_t = k | F_t)`` from the forward recursion
only. Smoothed probabilities ``P(S_t | F_T)`` are not used. The
supervised block predicts the probability that the forward stress label
equals one, with out-of-fold scores produced by :class:`PurgedKFold`.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from core.purged_cv import PurgedKFold


class CausalGaussianHMM:
    """Two-or-more-state Gaussian HMM with variance-sorted forward filter.

    Parameters
    ----------
    n_regimes : int
        Number of hidden states. After fitting, state 0 has the smallest
        emission variance and the last state has the largest.
    covariance_type : str
        ``diag`` or ``full``, passed to ``hmmlearn``.
    n_iter : int
        EM iteration cap.
    tol : float
        EM convergence tolerance.
    min_covar : float
        Diagonal floor used by ``hmmlearn``.
    random_state : int
        Seed for the EM initialization.

    Notes
    -----
    Parameters are estimated on the matrix passed to :meth:`fit`. Once
    those parameters are fixed, :meth:`filter_proba` is a function only of
    the observations up to the date being scored. Changing a later row
    cannot change an earlier filtered distribution.
    """

    def __init__(
        self,
        n_regimes: int,
        covariance_type: str,
        n_iter: int,
        tol: float,
        min_covar: float,
        random_state: int,
    ) -> None:
        if int(n_regimes) < 2:
            raise ValueError("n_regimes must be at least 2.")
        if covariance_type not in {"diag", "full"}:
            raise ValueError("covariance_type must be 'diag' or 'full'.")
        self.n_regimes = int(n_regimes)
        self.covariance_type = str(covariance_type)
        self.n_iter = int(n_iter)
        self.tol = float(tol)
        self.min_covar = float(min_covar)
        self.random_state = int(random_state)
        self.model_: Any = None
        self.state_order_: np.ndarray | None = None

    def fit(self, features: np.ndarray) -> "CausalGaussianHMM":
        """Estimate emission and transition parameters.

        Parameters
        ----------
        features : numpy.ndarray
            In-sample observation matrix with shape ``(n_samples, n_features)``.
            Rows must be chronological. Do not include out-of-sample rows.

        Returns
        -------
        CausalGaussianHMM
            Fitted instance with states sorted by ascending variance.
        """
        from hmmlearn.hmm import GaussianHMM

        matrix = np.asarray(features, dtype=float)
        if matrix.ndim != 2:
            raise ValueError("HMM features must be a 2-d array.")
        if np.isnan(matrix).any():
            raise ValueError("HMM features contain NaN. Drop incomplete rows first.")
        model = GaussianHMM(
            n_components=self.n_regimes,
            covariance_type=self.covariance_type,
            n_iter=self.n_iter,
            tol=self.tol,
            min_covar=self.min_covar,
            random_state=self.random_state,
        )
        model.fit(matrix)
        self.model_ = model
        self._sort_states_by_variance()
        return self

    def filter_proba(self, features: np.ndarray) -> np.ndarray:
        """Filtered state probabilities using the forward algorithm.

        Parameters
        ----------
        features : numpy.ndarray
            Chronological observations, shape ``(T, n_features)``.
            Parameters learned in :meth:`fit` are held fixed.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(T, n_regimes)`` whose row ``t`` is
            ``P(S_t | x_0, ..., x_t)``. Rows sum to one.
        """
        self._check_fitted()
        matrix = np.asarray(features, dtype=float)
        if matrix.ndim != 2:
            raise ValueError("HMM features must be a 2-d array.")
        if np.isnan(matrix).any():
            raise ValueError("filter_proba does not accept missing observations.")
        model = self.model_
        log_emit = _log_emissions(
            matrix,
            np.asarray(model.means_, dtype=float),
            np.array(model._covars_, dtype=float, copy=True),
            self.covariance_type,
        )
        log_start = np.log(np.clip(np.asarray(model.startprob_, dtype=float), 1e-300, None))
        log_trans = np.log(np.clip(np.asarray(model.transmat_, dtype=float), 1e-300, None))
        probabilities = _forward_filter(log_emit, log_start, log_trans)
        return probabilities

    def stress_probability(self, features: np.ndarray) -> np.ndarray:
        """Probability of the highest-variance state.

        Parameters
        ----------
        features : numpy.ndarray
            Observations in the same column order used to fit the model.

        Returns
        -------
        numpy.ndarray
            ``P(S_t = high-vol | F_t)`` with shape ``(T,)``.
        """
        probabilities = self.filter_proba(features)
        return probabilities[:, -1]

    def _sort_states_by_variance(self) -> None:
        """Permute HMM parameters so variance increases with the state index."""
        model = self.model_
        # ``covars_`` expands diagonals to full matrices on read and rejects
        # that shape on write. Permute the native parameter ``_covars_``.
        raw_covars = np.array(model._covars_, dtype=float, copy=True)
        variances = _state_variances(raw_covars, self.covariance_type)
        order = np.argsort(variances)
        self.state_order_ = order
        if np.array_equal(order, np.arange(order.size)):
            return
        model.means_ = np.asarray(model.means_, dtype=float)[order]
        model._covars_ = raw_covars[order]
        model.startprob_ = np.asarray(model.startprob_, dtype=float)[order]
        transition = np.asarray(model.transmat_, dtype=float)
        model.transmat_ = transition[np.ix_(order, order)]

    def _check_fitted(self) -> None:
        """Raise if :meth:`fit` has not been called."""
        if self.model_ is None:
            raise RuntimeError("CausalGaussianHMM must be fit before filtering.")


class PurgedBoostedRegimeClassifier:
    """Regularized LightGBM classifier with purged calibration.

    Parameters
    ----------
    config : mapping
        Repository configuration. LightGBM hyperparameters, the purged
        split, and the calibration method are read from it.
    """

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = config
        self.model_: Any = None
        self.calibrator_: Any = None
        self.calibration_method_: str = str(config["lightgbm"]["calibration"]).lower()
        self.feature_names_: list[str] | None = None
        self.oof_raw_: np.ndarray | None = None
        self.oof_calibrated_: np.ndarray | None = None
        self.fold_table_: pd.DataFrame | None = None

    def fit(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        pred_times: pd.Series,
        eval_times: pd.Series,
    ) -> "PurgedBoostedRegimeClassifier":
        """Fit the booster on in-sample rows and calibrate with OOF scores.

        Parameters
        ----------
        features : pandas.DataFrame
            In-sample features known at each row's close. Must not contain
            the forward label or any column built from prices after ``t``.
        labels : pandas.Series
            Binary stress labels aligned with ``features``.
        pred_times : pandas.Series
            Label start times ``t0``.
        eval_times : pandas.Series
            Label end times ``t1``.

        Returns
        -------
        PurgedBoostedRegimeClassifier
            Fitted classifier. Out-of-fold diagnostics are stored on the
            instance.
        """
        import lightgbm as lgb

        matrix = features.copy()
        target = labels.astype(int).to_numpy()
        self.feature_names_ = list(matrix.columns)
        params = _lightgbm_params(self.config)
        splitter = PurgedKFold(
            n_splits=int(self.config["cv"]["n_splits"]),
            embargo_pct=float(self.config["cv"]["embargo_pct"]),
            pred_times=pred_times,
            eval_times=eval_times,
        )
        oof_raw = np.full(len(matrix), np.nan, dtype=float)
        fold_rows: list[dict[str, float | int]] = []
        for fold_id, (train_idx, test_idx) in enumerate(splitter.split(matrix), start=1):
            y_train = target[train_idx]
            if np.unique(y_train).size < 2:
                oof_raw[test_idx] = float(np.mean(y_train)) if y_train.size else 0.0
                fold_rows.append(_empty_fold_row(fold_id, train_idx, test_idx, len(matrix)))
                continue
            fold_params = dict(params)
            if bool(self.config["lightgbm"]["use_scale_pos_weight"]):
                fold_params["scale_pos_weight"] = _positive_weight(y_train)
            fold_model = lgb.LGBMClassifier(**fold_params)
            fold_model.fit(matrix.iloc[train_idx], y_train)
            scored = _positive_probability(fold_model, matrix.iloc[test_idx])
            oof_raw[test_idx] = scored
            fold_rows.append(
                _fold_metrics(fold_id, train_idx, test_idx, len(matrix), target[test_idx], scored)
            )

        self.oof_raw_ = oof_raw
        self.fold_table_ = pd.DataFrame(fold_rows)
        observed = ~np.isnan(oof_raw)
        self.calibrator_ = _fit_calibrator(
            oof_raw[observed], target[observed], self.calibration_method_
        )
        self.oof_calibrated_ = self._apply_calibrator(oof_raw)

        final_params = dict(params)
        if bool(self.config["lightgbm"]["use_scale_pos_weight"]):
            final_params["scale_pos_weight"] = _positive_weight(target)
        self.model_ = lgb.LGBMClassifier(**final_params)
        self.model_.fit(matrix, target)
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """Calibrated probability of the stress label.

        Parameters
        ----------
        features : pandas.DataFrame
            Feature matrix with the training columns.

        Returns
        -------
        numpy.ndarray
            ``P(Y = 1 | X)`` after Platt or isotonic calibration.
        """
        if self.model_ is None or self.calibrator_ is None:
            raise RuntimeError("Classifier must be fit before prediction.")
        raw = _positive_probability(self.model_, features)
        return self._apply_calibrator(raw)

    def _apply_calibrator(self, raw_scores: np.ndarray) -> np.ndarray:
        """Map raw class probabilities through the fitted calibrator."""
        raw_scores = np.asarray(raw_scores, dtype=float)
        finite = ~np.isnan(raw_scores)
        calibrated = np.full(raw_scores.shape, np.nan, dtype=float)
        if not np.any(finite):
            return calibrated
        if self.calibration_method_ == "platt":
            mapped = self.calibrator_.predict_proba(raw_scores[finite].reshape(-1, 1))[:, 1]
        else:
            mapped = np.asarray(self.calibrator_.predict(raw_scores[finite]), dtype=float)
        calibrated[finite] = np.clip(mapped, 0.0, 1.0)
        return calibrated


def insample_standardizer(
    features: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """Mean and standard deviation estimated on the in-sample window only.

    Parameters
    ----------
    features : pandas.DataFrame
        In-sample HMM observations, already restricted to the fit window.

    Returns
    -------
    mean, scale : pandas.Series
        Column location and unit scale. Zero scales are replaced by one
        so a constant column does not explode the emission density.
    """
    mean = features.mean(axis=0)
    scale = features.std(axis=0, ddof=1).replace(0.0, 1.0)
    return mean, scale


def apply_standardizer(
    features: pd.DataFrame,
    mean: pd.Series,
    scale: pd.Series,
) -> pd.DataFrame:
    """Apply a frozen in-sample standardizer.

    Parameters
    ----------
    features : pandas.DataFrame
        Observations in the original units.
    mean, scale : pandas.Series
        Statistics from :func:`insample_standardizer`.

    Returns
    -------
    pandas.DataFrame
        Standardized frame. Out-of-sample rows do not enter ``mean`` or
        ``scale``.
    """
    return (features - mean) / scale


def _state_variances(covars: np.ndarray, covariance_type: str) -> np.ndarray:
    """Total emission variance of each state, used only to sort labels."""
    covars = np.asarray(covars, dtype=float)
    if covariance_type == "full":
        return np.array([float(np.trace(component)) for component in covars])
    return np.sum(covars, axis=1)


def _log_emissions(
    features: np.ndarray,
    means: np.ndarray,
    covars: np.ndarray,
    covariance_type: str,
) -> np.ndarray:
    """Gaussian log-density of every observation under every state."""
    n_samples, _n_features = features.shape
    n_states = means.shape[0]
    log_density = np.empty((n_samples, n_states), dtype=float)
    if covariance_type == "diag":
        for state in range(n_states):
            variance = np.clip(covars[state], 1e-12, None)
            residual = features - means[state]
            log_density[:, state] = -0.5 * (
                np.sum(np.log(2.0 * np.pi * variance))
                + np.sum(residual ** 2 / variance, axis=1)
            )
        return log_density

    for state in range(n_states):
        covariance = covars[state]
        sign, logdet = np.linalg.slogdet(covariance)
        if sign <= 0:
            covariance = covariance + 1e-6 * np.eye(covariance.shape[0])
            _sign, logdet = np.linalg.slogdet(covariance)
        residual = features - means[state]
        solved = np.linalg.solve(covariance, residual.T).T
        quadratic = np.sum(residual * solved, axis=1)
        width = features.shape[1]
        log_density[:, state] = -0.5 * (
            width * np.log(2.0 * np.pi) + logdet + quadratic
        )
    return log_density


def _forward_filter(
    log_emit: np.ndarray,
    log_start: np.ndarray,
    log_trans: np.ndarray,
) -> np.ndarray:
    """Normalized forward probabilities.

    Parameters
    ----------
    log_emit : numpy.ndarray
        Log emission density, shape ``(T, K)``.
    log_start : numpy.ndarray
        Log initial distribution, shape ``(K,)``.
    log_trans : numpy.ndarray
        Log transition matrix, shape ``(K, K)``, with
        ``log_trans[i, j] = log P(S_t = j | S_{t-1} = i)``.

    Returns
    -------
    numpy.ndarray
        Filtered probabilities. ``alpha_t`` is computed from ``alpha_{t-1}``
        and ``x_t`` only.
    """
    n_samples, n_states = log_emit.shape
    log_alpha = np.empty((n_samples, n_states), dtype=float)
    log_alpha[0] = log_start + log_emit[0]
    for time in range(1, n_samples):
        mixed = log_alpha[time - 1][:, None] + log_trans
        log_alpha[time] = log_emit[time] + logsumexp(mixed, axis=0)
    log_norm = logsumexp(log_alpha, axis=1, keepdims=True)
    return np.exp(log_alpha - log_norm)


def _lightgbm_params(config: Mapping[str, Any]) -> dict[str, Any]:
    """Hyperparameters that are allowed to reach ``LGBMClassifier``."""
    block = config["lightgbm"]
    return {
        "objective": block["objective"],
        "max_depth": int(block["max_depth"]),
        "num_leaves": int(block["num_leaves"]),
        "min_child_samples": int(block["min_child_samples"]),
        "reg_alpha": float(block["reg_alpha"]),
        "reg_lambda": float(block["reg_lambda"]),
        "learning_rate": float(block["learning_rate"]),
        "n_estimators": int(block["n_estimators"]),
        "subsample": float(block["subsample"]),
        "colsample_bytree": float(block["colsample_bytree"]),
        "min_split_gain": float(block["min_split_gain"]),
        "subsample_freq": int(block["subsample_freq"]),
        "n_jobs": int(block["n_jobs"]),
        "verbosity": int(block["verbosity"]),
        "random_state": int(config["project"]["random_state"]),
    }


def _positive_probability(model: Any, features: pd.DataFrame) -> np.ndarray:
    """Column of ``predict_proba`` that corresponds to class 1."""
    probabilities = model.predict_proba(features)
    classes = list(model.classes_)
    if 1 not in classes:
        return np.zeros(len(features), dtype=float)
    return np.asarray(probabilities[:, classes.index(1)], dtype=float)


def _positive_weight(labels: np.ndarray) -> float:
    """Inverse frequency of the positive class inside one training fold."""
    positives = float(np.sum(labels == 1))
    negatives = float(np.sum(labels == 0))
    if positives <= 0.0:
        return 1.0
    return negatives / positives


def _fit_calibrator(
    scores: np.ndarray,
    labels: np.ndarray,
    method: str,
) -> Any:
    """Fit an isotonic map or a Platt logistic regression on OOF scores."""
    if scores.size == 0 or np.unique(labels).size < 2 or np.unique(scores).size < 2:
        return _IdentityCalibrator()
    if method == "platt":
        logistic = LogisticRegression(C=1.0, solver="lbfgs")
        logistic.fit(scores.reshape(-1, 1), labels.astype(int))
        return logistic
    if method == "isotonic":
        isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        isotonic.fit(scores, labels.astype(float))
        return isotonic
    raise ValueError("calibration must be 'isotonic' or 'platt'.")


def _fold_metrics(
    fold_id: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    n_samples: int,
    y_test: np.ndarray,
    scores: np.ndarray,
) -> dict[str, float | int]:
    """One purged-fold diagnostic row."""
    from core.validation_metrics import brier_score, roc_auc

    return {
        "fold": fold_id,
        "n_train": int(train_idx.size),
        "n_test": int(test_idx.size),
        "n_removed": int(n_samples - train_idx.size - test_idx.size),
        "brier": brier_score(y_test, scores),
        "roc_auc": roc_auc(y_test, scores),
    }


def _empty_fold_row(
    fold_id: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    n_samples: int,
) -> dict[str, float | int]:
    """Placeholder row when a training fold has a single class."""
    return {
        "fold": fold_id,
        "n_train": int(train_idx.size),
        "n_test": int(test_idx.size),
        "n_removed": int(n_samples - train_idx.size - test_idx.size),
        "brier": float("nan"),
        "roc_auc": float("nan"),
    }


class _IdentityCalibrator:
    """Fallback used when OOF scores do not identify a calibration map."""

    def predict(self, scores: np.ndarray) -> np.ndarray:
        """Return scores unchanged."""
        return np.asarray(scores, dtype=float)

    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        """Two-column probabilities for the Platt code path."""
        positive = np.asarray(scores, dtype=float).reshape(-1)
        return np.column_stack([1.0 - positive, positive])
