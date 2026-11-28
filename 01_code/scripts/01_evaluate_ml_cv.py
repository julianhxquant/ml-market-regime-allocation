"""Purged cross-validation diagnostics and LaTeX tables.

The script can be executed on its own from the repository root::

    python 01_code/scripts/01_evaluate_ml_cv.py

That command runs the full pipeline. When ``main.py`` is the caller, only
:func:`export_evaluation` is used.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))


def export_evaluation(result: dict[str, Any]) -> None:
    """Write classification, portfolio, and SHAP tables.

    Parameters
    ----------
    result : dict
        Artifact bundle produced by ``main.run_pipeline``.
    """
    root: Path = result["root"]
    table_dir = root / "02_output" / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    fold_table = result["fold_table"].copy()
    classification = result["classification"].copy()
    performance = result["performance"].copy()
    shap_table = _shap_table(result)

    _write_pair(fold_table, table_dir, "purged_cv_fold_metrics", "Purged K-fold classification diagnostics", "tab:purged-cv")
    _write_pair(classification, table_dir, "classification_metrics", "Out-of-sample stress-probability scores", "tab:classification")
    _write_pair(
        performance,
        table_dir,
        "oos_portfolio_metrics",
        (
            "Out-of-sample portfolio performance. Return and volatility are "
            "annualized. Max DD is the maximum drawdown. Turnover is average "
            "annual one-way turnover. DSR is the deflated Sharpe ratio."
        ),
        "tab:performance",
        column_labels={
            "ann_return": "Return",
            "ann_volatility": "Vol.",
            "sharpe": "Sharpe",
            "sortino": "Sortino",
            "calmar": "Calmar",
            "max_drawdown": "Max DD",
            "ann_turnover": "Turnover",
            "deflated_sharpe": "DSR",
        },
        small=True,
    )
    _write_pair(shap_table, table_dir, "shap_importance", "Mean absolute SHAP values", "tab:shap")
    _write_headline(classification, performance, table_dir / "headline_results.tex")
    result["shap_table"] = shap_table


def _shap_table(result: dict[str, Any]) -> pd.DataFrame:
    """Mean absolute SHAP values on an out-of-sample feature sample.

    Attribution is computed on the uncalibrated booster. The allocation
    uses the calibrated probability, which is a monotone map of this score
    when isotonic or Platt calibration is fit.
    """
    import shap

    config = result["config"]
    features: pd.DataFrame = result["features"]
    columns: list[str] = result["feature_columns"]
    oos_start = pd.Timestamp(config["data"]["oos_start"])
    oos_end = pd.Timestamp(config["data"]["oos_end"])
    sample_frame = features.loc[oos_start:oos_end, columns].dropna(how="any")
    limit = int(config["output"]["shap_max_samples"])
    seed = int(config["project"]["random_state"])
    if len(sample_frame) > limit:
        sample_frame = sample_frame.sample(n=limit, random_state=seed).sort_index()

    booster = result["classifier"].model_.booster_
    explainer = shap.TreeExplainer(booster)
    values = explainer.shap_values(sample_frame)
    matrix = _positive_shap(values)
    importance = np.mean(np.abs(matrix), axis=0)
    table = pd.DataFrame({"mean_abs_shap": importance}, index=columns)
    table.index.name = "feature"
    table = table.sort_values("mean_abs_shap", ascending=False)
    return table


def _positive_shap(values: object) -> np.ndarray:
    """Reduce SHAP output to a ``(n_samples, n_features)`` positive-class array."""
    if isinstance(values, list):
        array = np.asarray(values[-1], dtype=float)
    else:
        array = np.asarray(values, dtype=float)
    if array.ndim == 3:
        array = array[:, :, -1]
    if array.ndim != 2:
        raise ValueError(f"Unexpected SHAP array shape {array.shape}.")
    return array


def _write_pair(
    frame: pd.DataFrame,
    table_dir: Path,
    stem: str,
    caption: str,
    label: str,
    column_labels: dict[str, str] | None = None,
    small: bool = False,
) -> None:
    """Write one CSV and one booktabs TeX table."""
    frame.to_csv(table_dir / f"{stem}.csv", index=True)
    latex = _frame_to_latex(frame, caption, label, column_labels=column_labels, small=small)
    (table_dir / f"{stem}.tex").write_text(latex, encoding="utf-8")


def _frame_to_latex(
    frame: pd.DataFrame,
    caption: str,
    label: str,
    column_labels: dict[str, str] | None = None,
    small: bool = False,
) -> str:
    """Render a small numeric frame as a booktabs table."""
    display = frame.copy()
    formatted = display.map(_format_cell) if hasattr(display, "map") else display.applymap(_format_cell)
    labels = column_labels or {}
    header_cells = [" "] + [_escape(labels.get(str(column), str(column))) for column in formatted.columns]
    alignment = "l" + "r" * len(formatted.columns)
    size_open = ["{\\small", "\\setlength{\\tabcolsep}{4pt}"] if small else []
    size_close = ["}"] if small else []
    lines = [
        "\\begin{table}[ht]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        *size_open,
        f"\\begin{{tabular}}{{{alignment}}}",
        "\\toprule",
        " & ".join(header_cells) + " \\\\",
        "\\midrule",
    ]
    for index, row in formatted.iterrows():
        cells = [_escape(str(index))] + [str(value) for value in row.tolist()]
        lines.append(" & ".join(cells) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", *size_close, "\\end{table}", ""])
    return "\n".join(lines)


def _format_cell(value: object) -> str:
    """Format numbers for a paper table and leave text untouched."""
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "--"
        return f"{float(value):.4f}"
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return str(int(value))
    return _escape(str(value))


def _write_headline(
    classification: pd.DataFrame,
    performance: pd.DataFrame,
    path: Path,
) -> None:
    """Write a short results paragraph that the research note can input."""
    light = performance.loc["LightGBM Allocation"]
    hmm = performance.loc["HMM Allocation"]
    static = performance.loc["Static 60/40"]
    hold = performance.loc["Buy and Hold SPY"]
    light_auc = classification.loc["LightGBM calibrated", "roc_auc"]
    light_brier = classification.loc["LightGBM calibrated", "brier"]
    hmm_auc = classification.loc["HMM filtered high-vol", "roc_auc"]
    paragraph = (
        "On the configured out-of-sample window the buy-and-hold equity book "
        f"compounded at {_pct(hold['ann_return'])} with a Sharpe ratio of "
        f"{hold['sharpe']:.2f} and a maximum drawdown of {_pct(hold['max_drawdown'])}. "
        f"The static 60/40 mix compounded at {_pct(static['ann_return'])} "
        f"(Sharpe {static['sharpe']:.2f}, maximum drawdown {_pct(static['max_drawdown'])}). "
        f"The causal HMM allocation compounded at {_pct(hmm['ann_return'])} "
        f"(Sharpe {hmm['sharpe']:.2f}, maximum drawdown {_pct(hmm['max_drawdown'])}, "
        f"deflated Sharpe {hmm['deflated_sharpe']:.2f}). "
        f"The calibrated LightGBM allocation compounded at {_pct(light['ann_return'])} "
        f"(Sharpe {light['sharpe']:.2f}, Sortino {light['sortino']:.2f}, "
        f"Calmar {light['calmar']:.2f}, maximum drawdown {_pct(light['max_drawdown'])}, "
        f"average annual one-way turnover {light['ann_turnover']:.2f}, "
        f"deflated Sharpe {light['deflated_sharpe']:.2f}). "
        f"Scored against the forward volatility-stress label, the LightGBM probability "
        f"has out-of-sample ROC-AUC {_num(light_auc)} and Brier score {_num(light_brier)}. "
        f"The HMM filtered high-volatility probability, which is not trained on that label, "
        f"has ROC-AUC {_num(hmm_auc)}. "
        "These figures are produced by the pipeline from \\texttt{01\\_code/config.yaml}; "
        "they are not typed by hand."
    )
    path.write_text(paragraph + "\n", encoding="utf-8")


def _pct(value: object) -> str:
    """Format a signed decimal return as a LaTeX percentage."""
    number = float(value)
    if not np.isfinite(number):
        return "--"
    return f"{100.0 * number:.2f}\\%"


def _num(value: object) -> str:
    """Format a finite decimal, or an em dash."""
    number = float(value)
    if not np.isfinite(number):
        return "--"
    return f"{number:.3f}"


def _escape(text: str) -> str:
    """Escape characters that are active in LaTeX text."""
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
    )


def main() -> None:
    """Run the full research pipeline, including tables."""
    from main import run_pipeline

    run_pipeline()


if __name__ == "__main__":
    main()
