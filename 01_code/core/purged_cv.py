"""Purged and embargoed K-fold splitting.

The splitter follows the overlapping-label argument in López de Prado
(2018). A training label interval ``[t0_i, t1_i]`` is removed when it
intersects any test label interval. An additional embargo of
``floor(T * embargo_pct)`` bars after the last test index removes
serially correlated neighbours that purging alone would keep.

Folds are contiguous in the row order of ``X``. Callers must pass rows
sorted by time.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import BaseCrossValidator


def embargo_length(n_samples: int, embargo_pct: float) -> int:
    """Return the post-test embargo width in bars.

    Parameters
    ----------
    n_samples : int
        Number of supervised rows, ``T``.
    embargo_pct : float
        Fraction of ``T`` embargoed after each test fold.

    Returns
    -------
    int
        ``floor(T * embargo_pct)``.
    """
    if n_samples < 0:
        raise ValueError("n_samples must be non-negative.")
    if not 0.0 <= embargo_pct < 1.0:
        raise ValueError("embargo_pct must lie in [0, 1).")
    return int(np.floor(n_samples * embargo_pct))


def purged_train_indices(
    pred_times: np.ndarray,
    eval_times: np.ndarray,
    test_indices: np.ndarray,
    embargo: int,
) -> np.ndarray:
    """Training indices that survive purging and the embargo.

    Parameters
    ----------
    pred_times : numpy.ndarray
        Label start ``t0`` for every row, sorted in the same order as ``X``.
    eval_times : numpy.ndarray
        Label end ``t1`` for every row. Must be at least ``t0``.
    test_indices : numpy.ndarray
        Integer positions belonging to the test fold.
    embargo : int
        Number of bars after the last test position to drop.

    Returns
    -------
    numpy.ndarray
        Strictly increasing training positions.

    Notes
    -----
    Overlap uses closed intervals: row ``i`` overlaps test row ``j`` when
    ``t0_i <= t1_j`` and ``t1_i >= t0_j``. The embargo window is
    ``(last_test, last_test + embargo]`` in positional index space.
    """
    if pred_times.shape != eval_times.shape:
        raise ValueError("pred_times and eval_times must have the same shape.")
    n_samples = int(pred_times.shape[0])
    test_indices = np.asarray(test_indices, dtype=int)
    if test_indices.size == 0:
        raise ValueError("A test fold cannot be empty.")
    if np.any(test_indices < 0) or np.any(test_indices >= n_samples):
        raise IndexError("test_indices fall outside the sample.")

    test_t0 = pred_times[test_indices]
    test_t1 = eval_times[test_indices]
    starts_before_test_ends = pred_times[:, None] <= test_t1[None, :]
    ends_after_test_starts = eval_times[:, None] >= test_t0[None, :]
    overlap = np.any(starts_before_test_ends & ends_after_test_starts, axis=1)

    keep = ~overlap
    keep[test_indices] = False
    if embargo > 0:
        last = int(np.max(test_indices))
        embargo_stop = min(n_samples, last + 1 + embargo)
        keep[last + 1 : embargo_stop] = False
    return np.flatnonzero(keep)


class PurgedKFold(BaseCrossValidator):
    """Contiguous K-fold splitter with purging and a post-test embargo.

    Parameters
    ----------
    n_splits : int
        Number of contiguous folds. Must be at least 2.
    embargo_pct : float
        Embargo width as a fraction of the sample length passed to
        :meth:`split`.
    pred_times : array-like
        Label start time of each row.
    eval_times : array-like
        Label end time of each row. The supervised label is assumed to
        depend on information inside ``[pred_times, eval_times]``.
    """

    def __init__(
        self,
        n_splits: int = 5,
        embargo_pct: float = 0.02,
        pred_times: np.ndarray | pd.Series | None = None,
        eval_times: np.ndarray | pd.Series | None = None,
    ) -> None:
        super().__init__()
        if int(n_splits) < 2:
            raise ValueError("n_splits must be at least 2.")
        if not 0.0 <= float(embargo_pct) < 1.0:
            raise ValueError("embargo_pct must lie in [0, 1).")
        self.n_splits = int(n_splits)
        self.embargo_pct = float(embargo_pct)
        self.pred_times = pred_times
        self.eval_times = eval_times

    def get_n_splits(
        self,
        X: object = None,
        y: object = None,
        groups: object = None,
    ) -> int:
        """Return the number of folds.

        Parameters
        ----------
        X, y, groups : object, optional
            Ignored. Present to match the scikit-learn splitter signature.

        Returns
        -------
        int
            ``n_splits``.
        """
        del X, y, groups
        return self.n_splits

    def split(
        self,
        X: object,
        y: object = None,
        groups: object = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield purged training indices and contiguous test indices.

        Parameters
        ----------
        X : array-like
            Feature matrix. Only the row count is used.
        y : array-like, optional
            Ignored.
        groups : array-like, optional
            Ignored. Label times are read from the constructor.

        Yields
        ------
        train_indices : numpy.ndarray
            Rows whose labels do not overlap the test fold and that sit
            outside the embargo window.
        test_indices : numpy.ndarray
            Contiguous positional fold.
        """
        del y, groups
        n_samples = _n_rows(X)
        pred_times, eval_times = _coerce_times(self.pred_times, self.eval_times, n_samples)
        if np.any(eval_times < pred_times):
            raise ValueError("Every eval time must be on or after its pred time.")
        embargo = embargo_length(n_samples, self.embargo_pct)
        for test_indices in np.array_split(np.arange(n_samples), self.n_splits):
            test_indices = np.asarray(test_indices, dtype=int)
            train_indices = purged_train_indices(
                pred_times, eval_times, test_indices, embargo
            )
            yield train_indices, test_indices


def _n_rows(X: object) -> int:
    """Row count for a matrix or a sequence."""
    shape = getattr(X, "shape", None)
    if shape is not None and len(shape) > 0:
        return int(shape[0])
    try:
        return len(X)  # type: ignore[arg-type]
    except TypeError as exc:
        raise TypeError("X must expose a row count.") from exc


def _coerce_times(
    pred_times: np.ndarray | pd.Series | None,
    eval_times: np.ndarray | pd.Series | None,
    n_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert label clocks to comparable one-dimensional arrays."""
    if pred_times is None or eval_times is None:
        raise ValueError("PurgedKFold requires pred_times and eval_times.")
    pred = _as_time_array(pred_times)
    eval_ = _as_time_array(eval_times)
    if pred.shape[0] != n_samples or eval_.shape[0] != n_samples:
        raise ValueError(
            "pred_times and eval_times must have one entry per row of X."
        )
    return pred, eval_


def _as_time_array(values: np.ndarray | pd.Series) -> np.ndarray:
    """Normalize timestamps or numeric clocks to a 1-d numpy array."""
    if isinstance(values, pd.Series):
        if pd.api.types.is_datetime64_any_dtype(values) or pd.api.types.is_object_dtype(values):
            converted = pd.to_datetime(values)
            if converted.isna().any():
                raise ValueError("Label times contain missing values.")
            return converted.to_numpy()
        return values.to_numpy()
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError("Label times must be one-dimensional.")
    if np.issubdtype(array.dtype, np.datetime64):
        return array
    if array.dtype == object:
        converted = pd.to_datetime(pd.Series(array))
        if converted.isna().any():
            raise ValueError("Label times contain missing values.")
        return converted.to_numpy()
    return array
