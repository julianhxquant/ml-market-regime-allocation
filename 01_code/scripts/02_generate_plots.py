"""Publication figures for the regime-allocation study.

Run from the repository root::

    python 01_code/scripts/02_generate_plots.py

The module exposes :func:`generate_figures` so ``main.py`` can write the
same files without launching a second research run.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from core.data_loader import field_frame  # noqa: E402

_STRATEGY_COLOR = {
    "Buy and Hold SPY": "#4C4C4C",
    "Static 60/40": "#1F77B4",
    "HMM Allocation": "#D62728",
    "LightGBM Allocation": "#2CA02C",
}


def generate_figures(result: dict[str, Any]) -> None:
    """Write the three research figures under ``02_output/figures``.

    Parameters
    ----------
    result : dict
        Artifact bundle from ``main.run_pipeline``. SHAP values are taken
        from ``result['shap_table']`` when present and computed otherwise.
    """
    if "shap_table" not in result:
        import importlib.util

        script_path = _CODE_DIR / "scripts" / "01_evaluate_ml_cv.py"
        spec = importlib.util.spec_from_file_location("mlra_evaluate_shap", script_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {script_path}.")
        evaluator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(evaluator)
        result["shap_table"] = evaluator._shap_table(result)

    _apply_style()
    root: Path = result["root"]
    figure_dir = root / "02_output" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    dpi = int(result["config"]["output"]["figure_dpi"])
    _plot_regime_path(result, figure_dir / "spy_causal_regimes.png", dpi)
    _plot_shap(result["shap_table"], figure_dir / "shap_summary_bar.png", dpi)
    _plot_wealth(result, figure_dir / "oos_wealth_drawdown.png", dpi)


def _apply_style() -> None:
    """Serif, sparse spines, and a light grid for paper figures."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _plot_regime_path(result: dict[str, Any], path: Path, dpi: int) -> None:
    """Equity wealth path with causal high-volatility shading."""
    config = result["config"]
    equity = str(config["data"]["equity_ticker"])
    close = field_frame(result["panel"], equity, "Close")
    probability = result["hmm_probability"].dropna()
    common = close.index.intersection(probability.index)
    close = close.loc[common]
    probability = probability.loc[common]
    wealth = close / float(close.iloc[0]) * 100.0

    figure, axis = plt.subplots(figsize=(11.0, 6.0))
    dates = wealth.index
    for left, right, shade in zip(dates[:-1], dates[1:], probability.iloc[:-1]):
        alpha = 0.45 * float(np.clip(shade, 0.0, 1.0))
        if alpha <= 0.0:
            continue
        axis.axvspan(left, right, color="#9B2226", alpha=alpha, linewidth=0, zorder=0)
    axis.plot(dates, wealth.to_numpy(), color="#1D3557", linewidth=1.4, label="S&P 500 wealth (rebased)")
    oos_start = pd.Timestamp(config["data"]["oos_start"])
    if dates.min() < oos_start <= dates.max():
        axis.axvline(oos_start, color="#333333", linestyle="--", linewidth=1.0, label="Out-of-sample start")
    axis.set_yscale("log")
    axis.set_ylabel("Cumulative wealth (log scale, start = 100)")
    axis.set_xlabel("Date")
    axis.set_title("S&P 500 wealth shaded by the causal high-volatility probability")
    axis.legend(loc="upper left")
    axis.xaxis.set_major_locator(mdates.YearLocator(2))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    mapper = ScalarMappable(norm=Normalize(0.0, 1.0), cmap="Reds")
    mapper.set_array([])
    colorbar = figure.colorbar(mapper, ax=axis, pad=0.02, fraction=0.046)
    colorbar.set_label("Filtered high-volatility probability")
    figure.tight_layout()
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def _plot_shap(shap_table: pd.DataFrame, path: Path, dpi: int) -> None:
    """Horizontal bar chart of mean absolute SHAP values."""
    ranked = shap_table.sort_values("mean_abs_shap", ascending=True)
    figure, axis = plt.subplots(figsize=(8.5, 6.5))
    axis.barh(ranked.index.astype(str), ranked["mean_abs_shap"].to_numpy(), color="#1D3557")
    axis.set_xlabel("Mean absolute SHAP value")
    axis.set_ylabel("Feature")
    axis.set_title("Out-of-sample feature attribution")
    figure.tight_layout()
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def _plot_wealth(result: dict[str, Any], path: Path, dpi: int) -> None:
    """Out-of-sample wealth and drawdown for the four books."""
    figure, axes = plt.subplots(2, 1, figsize=(11.0, 7.2), sharex=True)
    for name, returns in result["net_returns"].items():
        wealth = (1.0 + returns.fillna(0.0)).cumprod()
        drawdown = wealth / wealth.cummax() - 1.0
        color = _STRATEGY_COLOR.get(name, "#333333")
        axes[0].plot(wealth.index, wealth.to_numpy(), label=name, color=color, linewidth=1.4)
        axes[1].plot(drawdown.index, drawdown.to_numpy(), label=name, color=color, linewidth=1.2)
    axes[0].set_ylabel("Growth of 1")
    axes[0].set_title("Out-of-sample cumulative wealth")
    axes[0].legend(loc="upper left", ncol=2)
    axes[1].set_ylabel("Drawdown")
    axes[1].set_xlabel("Date")
    axes[1].set_title("Out-of-sample drawdown")
    axes[1].xaxis.set_major_locator(mdates.YearLocator(1))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    figure.tight_layout()
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Run the full pipeline, which writes the figures."""
    from main import run_pipeline

    run_pipeline()


if __name__ == "__main__":
    main()
