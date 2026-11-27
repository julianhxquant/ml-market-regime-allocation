"""End-to-end causal regime research pipeline.

Run from the repository root::

    python 01_code/main.py

Every path is anchored to the repository root via :func:`core.data_loader.project_root`,
so the working directory does not decide where data and figures are written.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from core.data_loader import (  # noqa: E402
    field_frame,
    load_config,
    load_market_panel,
    project_root,
    require,
    ticker_key,
)
from core.dynamic_allocator import (  # noqa: E402
    blend_stress_weights,
    constant_weights,
    run_allocation,
)
from core.feature_engineering import (  # noqa: E402
    build_feature_frame,
    feature_column_names,
    simple_asset_returns,
)
from core.regime_models import (  # noqa: E402
    CausalGaussianHMM,
    PurgedBoostedRegimeClassifier,
    apply_standardizer,
    insample_standardizer,
)
from core.validation_metrics import classification_table, performance_table  # noqa: E402

LOGGER = logging.getLogger("ml_market_regime_allocation")


def run_pipeline(config_path: Path | None = None) -> dict[str, Any]:
    """Fit both regime models, allocate, and write tables and figures.

    Parameters
    ----------
    config_path : pathlib.Path, optional
        Override for ``01_code/config.yaml``.

    Returns
    -------
    dict
        In-memory artifacts used by the table and figure writers.
    """
    root = project_root()
    _configure_logging(root)
    config = load_config(config_path)
    LOGGER.info("Loading market panel.")
    panel = load_market_panel(config, root)
    panel = _slice_history(panel, config)
    features = build_feature_frame(panel, config)
    processed = root / "00_data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    features.to_csv(processed / "features.csv", index=True)

    hmm_probability = _fit_hmm_probability(features, config)
    classifier, feature_columns = _fit_classifier(features, config)
    boosted_probability = _boosted_probability(classifier, features, feature_columns, config)

    probabilities = pd.DataFrame(
        {
            "hmm_high_vol": hmm_probability,
            "lightgbm_stress": boosted_probability,
        }
    )
    probabilities.to_csv(processed / "regime_probabilities.csv", index=True)

    books = _build_books(features, panel, config, hmm_probability, boosted_probability)
    result: dict[str, Any] = {
        "config": config,
        "root": root,
        "panel": panel,
        "features": features,
        "feature_columns": feature_columns,
        "classifier": classifier,
        "hmm_probability": hmm_probability,
        "boosted_probability": boosted_probability,
        "books": books,
    }
    result.update(_evaluation_frames(result))

    tables = _load_script("01_evaluate_ml_cv.py")
    plots = _load_script("02_generate_plots.py")
    tables.export_evaluation(result)
    plots.generate_figures(result)
    LOGGER.info("Pipeline finished. Tables and figures are in 02_output.")
    return result


def _configure_logging(root: Path) -> None:
    """Log to the console and to ``03_temp/pipeline.log``."""
    log_dir = root / "03_temp"
    log_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(log_dir / "pipeline.log", mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    LOGGER.addHandler(file_handler)
    LOGGER.addHandler(stream_handler)


def _slice_history(panel: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Keep the declared history window, including pre-sample warmup."""
    start = pd.Timestamp(require(config, "data", "history_start"))
    end = pd.Timestamp(require(config, "data", "oos_end"))
    sliced = panel.loc[(panel.index >= start) & (panel.index <= end)].copy()
    if sliced.empty:
        raise RuntimeError("Market panel is empty on the configured date range.")
    return sliced


def _fit_hmm_probability(features: pd.DataFrame, config: dict[str, Any]) -> pd.Series:
    """Fit the HMM on the in-sample window and filter through the OOS end.

    Parameters are estimated only on rows inside the in-sample dates.
    The forward filter then runs from the first in-sample row through the
    out-of-sample end with those parameters held fixed.
    """
    columns = [str(name) for name in require(config, "hmm", "observation_columns")]
    missing = [name for name in columns if name not in features.columns]
    if missing:
        raise KeyError(f"HMM observation columns are missing: {missing}")

    insample_start = pd.Timestamp(require(config, "data", "insample_start"))
    insample_end = pd.Timestamp(require(config, "data", "insample_end"))
    oos_end = pd.Timestamp(require(config, "data", "oos_end"))
    window = features.loc[:oos_end, columns]
    complete = window.dropna(how="any")
    path = complete.loc[insample_start:oos_end]
    if path.empty:
        raise RuntimeError("No complete HMM observations inside the research window.")
    insample = path.loc[insample_start:insample_end]
    if len(insample) < 50:
        raise RuntimeError("In-sample HMM window is too short to estimate emissions.")

    mean, scale = insample_standardizer(insample)
    standardized = apply_standardizer(path, mean, scale)
    model = CausalGaussianHMM(
        n_regimes=int(require(config, "hmm", "n_regimes")),
        covariance_type=str(require(config, "hmm", "covariance_type")),
        n_iter=int(require(config, "hmm", "n_iter")),
        tol=float(require(config, "hmm", "tol")),
        min_covar=float(require(config, "hmm", "min_covar")),
        random_state=int(require(config, "project", "random_state")),
    )
    LOGGER.info("Fitting Gaussian HMM on %s in-sample rows.", len(insample))
    model.fit(standardized.loc[insample.index].to_numpy())
    filtered = model.stress_probability(standardized.to_numpy())
    probability = pd.Series(filtered, index=standardized.index, name="hmm_high_vol")
    LOGGER.info("HMM filtered probabilities cover %s rows.", len(probability))
    return probability


def _fit_classifier(
    features: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[PurgedBoostedRegimeClassifier, list[str]]:
    """Train the boosted classifier on labels that are fully known in-sample.

    A row is eligible only when its feature vector is complete and its
    label end time ``t1`` falls on or before ``insample_end``. Labels that
    reach into the out-of-sample window are excluded from training.
    """
    columns = feature_column_names(features)
    insample_start = pd.Timestamp(require(config, "data", "insample_start"))
    insample_end = pd.Timestamp(require(config, "data", "insample_end"))
    eligible = features.loc[insample_start:insample_end].dropna(subset=columns + ["label", "label_t1"])
    eligible = eligible.loc[eligible["label_t1"] <= insample_end]
    if eligible["label"].nunique() < 2:
        raise RuntimeError("In-sample labels contain a single class.")
    LOGGER.info("Training LightGBM on %s purged-eligible in-sample rows.", len(eligible))
    classifier = PurgedBoostedRegimeClassifier(config)
    classifier.fit(
        eligible[columns],
        eligible["label"],
        eligible["label_t0"],
        eligible["label_t1"],
    )
    return classifier, columns


def _boosted_probability(
    classifier: PurgedBoostedRegimeClassifier,
    features: pd.DataFrame,
    columns: list[str],
    config: dict[str, Any],
) -> pd.Series:
    """Calibrated stress probabilities from the close of each eligible date."""
    insample_start = pd.Timestamp(require(config, "data", "insample_start"))
    oos_end = pd.Timestamp(require(config, "data", "oos_end"))
    usable = features.loc[insample_start:oos_end, columns].dropna(how="any")
    scored = classifier.predict_proba(usable)
    return pd.Series(scored, index=usable.index, name="lightgbm_stress")


def _build_books(
    features: pd.DataFrame,
    panel: pd.DataFrame,
    config: dict[str, Any],
    hmm_probability: pd.Series,
    boosted_probability: pd.Series,
) -> dict[str, pd.DataFrame]:
    """Lagged, cost-adjusted books for the two models and two benchmarks."""
    portfolio = [str(ticker) for ticker in require(config, "data", "portfolio_assets")]
    assets = [ticker_key(ticker) for ticker in portfolio]
    returns = simple_asset_returns(panel, portfolio)
    low = _remap_weights(require(config, "allocation", "low_stress_weights"))
    high = _remap_weights(require(config, "allocation", "high_stress_weights"))
    static = _remap_weights(require(config, "data", "static_weights"))
    cost = float(require(config, "allocation", "transaction_cost_bps"))

    hmm_targets = blend_stress_weights(hmm_probability, assets, low, high)
    boosted_targets = blend_stress_weights(boosted_probability, assets, low, high)
    static_targets = constant_weights(returns.index, assets, static)
    buy_hold = constant_weights(
        returns.index,
        assets,
        {asset: 1.0 if asset == assets[0] else 0.0 for asset in assets},
    )
    return {
        "HMM Allocation": run_allocation(hmm_targets, returns, cost, rebalance=True),
        "LightGBM Allocation": run_allocation(boosted_targets, returns, cost, rebalance=True),
        "Static 60/40": run_allocation(static_targets, returns, cost, rebalance=True),
        "Buy and Hold SPY": run_allocation(buy_hold, returns, cost, rebalance=False),
    }


def _evaluation_frames(result: dict[str, Any]) -> dict[str, Any]:
    """Out-of-sample metric tables and the aligned wealth-return panel."""
    config = result["config"]
    oos_start = pd.Timestamp(require(config, "data", "oos_start"))
    oos_end = pd.Timestamp(require(config, "data", "oos_end"))
    annualization = float(require(config, "project", "annualization_factor"))
    risk_free = float(require(config, "validation", "risk_free_rate"))
    n_trials = int(require(config, "validation", "n_trials"))

    net = {
        name: book["net_return"].loc[oos_start:oos_end]
        for name, book in result["books"].items()
    }
    turnover = {
        name: book["turnover"].loc[oos_start:oos_end]
        for name, book in result["books"].items()
    }
    common = None
    for series in net.values():
        valid = series.dropna().index
        common = valid if common is None else common.intersection(valid)
    if common is None or len(common) == 0:
        raise RuntimeError("Out-of-sample books have no overlapping returns.")
    net = {name: series.loc[common] for name, series in net.items()}
    turnover = {name: series.loc[common] for name, series in turnover.items()}

    performance = performance_table(net, turnover, annualization, risk_free, n_trials)
    labels = result["features"]["label"].loc[oos_start:oos_end]
    scores = {
        "HMM filtered high-vol": result["hmm_probability"],
        "LightGBM calibrated": result["boosted_probability"],
    }
    classification = classification_table(scores, labels)
    fold_table = result["classifier"].fold_table_
    if fold_table is None:
        fold_table = pd.DataFrame()
    return {
        "net_returns": net,
        "turnover": turnover,
        "performance": performance,
        "classification": classification,
        "fold_table": fold_table,
        "oos_index": common,
    }


def _remap_weights(weights: dict[str, Any]) -> dict[str, float]:
    """Key target books by the same safe ticker names as the return matrix."""
    return {ticker_key(str(asset)): float(value) for asset, value in weights.items()}


def _load_script(filename: str) -> Any:
    """Load a numbered script by path so its functions can be called."""
    path = _CODE_DIR / "scripts" / filename
    spec = importlib.util.spec_from_file_location(f"mlra_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load script {path}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    run_pipeline()
