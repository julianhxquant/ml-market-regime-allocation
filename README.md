# Market Regime Allocation

Causal detection of low-volatility and high-volatility market regimes, and a
fully invested allocation across equities, long-duration Treasuries, and gold.
The research code is pure Python. There are no notebooks.

Two probability models are estimated on 2010--2019 and then frozen:

- A Gaussian hidden Markov model, scored with the forward filter
  `P(S_t | F_t)`. Smoothed probabilities are not used in the backtest.
- A heavily regularized LightGBM classifier trained with purged and embargoed
  K-fold cross-validation, then calibrated. It predicts a forward
  realized-volatility stress label.

Signals known at the close of date `t` are traded at that close and earn the
return of date `t+1`. Every tunable choice is read from `01_code/config.yaml`.

## Layout

| Path | Role |
| --- | --- |
| `00_data/raw`, `00_data/processed` | Vendor bars and the aligned panel |
| `01_code` | Configuration, library, scripts, tests |
| `02_output/tables`, `02_output/figures` | CSV, LaTeX tables, and figures |
| `03_temp` | Run log. Contents are git-ignored |
| `04_guide` | Research note, bibliography, and usage guide |

## Run

From the repository root, with the dependencies in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
python -m pytest 01_code/tests -q
python 01_code/main.py
```

`python 01_code/main.py` downloads prices, fits both models, writes the
out-of-sample tables, and writes the three figures. The note in
`04_guide/research_note.tex` reads those artifacts. See
`04_guide/usage_guide.md` for the leakage rules and the configuration keys.

This is a research codebase, not an investment recommendation. The out-of-sample
window is a single path, and the deflated Sharpe ratio only corrects for the
trial count stored in the configuration.
