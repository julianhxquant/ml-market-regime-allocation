# Usage guide

Run every command from the repository root. Paths inside the code are resolved
from the file location, so a different working directory is not required, but
the commands below assume the root so that `01_code` imports resolve the same
way the tests do.

## What each directory holds

`00_data/raw` stores one CSV per symbol after the first successful download
(`SPY.csv`, `TLT.csv`, `GLD.csv`, `HYG.csv`, `LQD.csv`, `VIX.csv`, `VIX3M.csv`).
`00_data/processed/aligned_ohlcv.csv` is the inner-joined trading calendar:
a date is kept only when every series has a close. Nothing is forward-filled.
`features.csv` and `regime_probabilities.csv` are written beside it. The
feature file contains the forward label. That column is a target, not an input.

`01_code/config.yaml` is the only place where tickers, dates, window lengths,
HMM size, LightGBM penalties, the embargo fraction, and transaction costs are
set. `01_code/main.py` is the orchestrator. The library lives in `01_code/core`.
`01_code/scripts/01_evaluate_ml_cv.py` writes the tables, including SHAP.
`01_code/scripts/02_generate_plots.py` writes the figures. Both scripts also
call the full pipeline when executed directly.

`02_output/tables` receives CSV and booktabs LaTeX for purged-fold scores,
out-of-sample classification, portfolio performance, and mean absolute SHAP.
`headline_results.tex` is a short paragraph generated from those numbers.
`02_output/figures` receives the three paper figures.

`03_temp/pipeline.log` is the run log. The directory is kept; its contents are
ignored by git.

`04_guide/research_note.tex` is the write-up. It inputs the generated paragraph,
tables, and figures. `references.bib` holds the citations.

## Commands

```bash
python -m pip install -r requirements.txt
python -m pytest 01_code/tests -q
python 01_code/main.py
python 01_code/scripts/01_evaluate_ml_cv.py
python 01_code/scripts/02_generate_plots.py
```

The two script entry points rerun the whole study. Use `main.py` for a single
pass. Set `data.force_refresh` to `true` in the YAML when the cached raw files
should be replaced.

Compile the note from `04_guide` after the pipeline has written its outputs:

```bash
cd 04_guide
pdflatex research_note
bibtex research_note
pdflatex research_note
pdflatex research_note
```

## Configuration keys

Dates are inclusive. `history_start` (2008-01-01) only warms trailing windows.
The HMM and the classifier are fit on `insample_start` through `insample_end`
(2010-01-01 through 2019-12-31). Portfolio and classification metrics are
computed on `oos_start` through `oos_end` (2020-01-01 through 2026-10-31).

`features.forward_horizon_days` is 5. The label on date `t` is 1 when the
annualized volatility of the next five equity log returns exceeds the trailing
quantile of equity realized volatility. That quantile uses only data through
`t`. The label becomes known at `label_t1`, five sessions later.

`hmm.n_regimes` is 2. After EM, states are sorted by emission variance, so
state 0 is low volatility and state 1 is high volatility.
`cv.n_splits` is 5 and `cv.embargo_pct` is 0.02, which sets an embargo of
`floor(T * 0.02)` bars after each test fold. `allocation.transaction_cost_bps`
is 5. LightGBM uses `max_depth` 3, `num_leaves` 7, `min_child_samples` 50,
`reg_alpha` 1, and `reg_lambda` 5.

Feature names follow the windows in the YAML: `rv_{window}`,
`parkinson_{window}`, `garman_klass_{window}`, `vix_term_slope`,
`vix_zscore_{window}`, `credit_return_spread`, `credit_momentum_{window}`,
`eq_bond_corr_{window}`, and `mom_{ticker}_{window}`. HMM inputs are listed
explicitly under `hmm.observation_columns`.

## Leakage controls

A feature on date `t` is a trailing function of prices up to the close of `t`.
Rolling windows are right-aligned and are not centered. The forward realized
volatility used in the label is shifted back onto date `t` and is excluded
from the model matrix by `feature_column_names`.

The HMM is fit on in-sample rows only. Location and scale of its observations
are also in-sample only. Filtered probabilities come from the forward
recursion. `hmmlearn`'s smoothed `predict_proba` is never called. Out-of-sample
probabilities at `t` depend on parameters frozen at the end of 2019 and on
observations from the in-sample start through `t`, not on later days.

Classifier training drops any in-sample row whose label end time falls after
`insample_end`, so a five-day label that reaches into January 2020 is not a
training target. Purged K-fold, used for out-of-fold calibration inside the
in-sample window, removes every training label interval that overlaps a test
label interval, then drops the embargo bars that follow the test fold. The
economic backtest does not use those cross-validation fits. It uses one model
refit on the eligible in-sample rows and evaluated on later dates.

The book earned on date `t` is the target chosen at the close of date `t-1`.
Changing today's stress probability changes the book that earns tomorrow's
return. One-way transaction costs, in basis points from the YAML, are deducted
from that net return.

## Tests

`01_code/tests/test_purged_cv_and_leakage.py` checks four facts:

1. Purged folds match an independently coded overlap-plus-embargo mask.
2. HMM filtered probabilities up to `t` do not change when observations after
   `t` are replaced, and they match the filter of the truncated sample.
3. Portfolio weights sum to one, and the held book equals the previous target.
4. Features at `t` are invariant to a shock in later prices, while the forward
   volatility label is not.

## Figures and tables

- `02_output/figures/spy_causal_regimes.png` -- rebased equity wealth, shaded by the filtered high-volatility probability, with the out-of-sample start marked.
- `02_output/figures/shap_summary_bar.png` -- mean absolute SHAP on an out-of-sample feature sample.
- `02_output/figures/oos_wealth_drawdown.png` -- buy-and-hold SPY, static 60/40, HMM allocation, and LightGBM allocation.
- `02_output/tables/oos_portfolio_metrics.tex` -- annualized return, volatility, Sharpe, Sortino, Calmar, max drawdown, turnover, and the deflated Sharpe ratio.
- `02_output/tables/classification_metrics.tex` -- Brier score and ROC-AUC.
- `02_output/tables/purged_cv_fold_metrics.tex` -- per-fold purged diagnostics.
- `02_output/tables/shap_importance.tex` -- the SHAP ranking.
