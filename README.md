# IRL Market Dynamics

A framework for studying **real stock price dynamics through inverse reinforcement
learning (IRL)**. It estimates the market-implied dynamics that IRL theory predicts:
the Geometric Mean Reversion (GMR) model of the market-optimal portfolio, and its
QED extension. Then it asks what they imply: default rates (via Kramers escape
over a potential barrier) and trading signals.

It began as two Coursera projects (*Machine Learning and Reinforcement Learning in
Finance*, Courses 3 and 4) and generalises them into tested, config-driven code.

## Install

```bash
pip install -e '.[dev]'        # add ,data for yfinance downloads
pytest                         # 74 tests, ~2 s
```

Put data files in `data/raw/` (they are git-ignored and not redistributable):
`dja_cap.csv` (Dow 30 market caps) and `spx_holdings_and_spx_closeprice.csv` (S&P 500 prices).

## Run

```bash
python experiments/run.py --config configs/qed_dji.yaml            # one experiment -> results/qed_dji/
python experiments/compare_models.py --config configs/qed_dji.yaml \
       --models log_ou gmr qed --covariances equicorrelation full  # model selection table
```

A run fits on the training period and writes everything to `results/<name>/`:

| file | contents |
|---|---|
| `fit.json`, `params.csv` | estimates, standard errors, convergence (reload with `FitResult.load`) |
| `metrics.json` | in/out-of-sample log-likelihood gain over zero drift, R², information coefficient, backtest stats |
| `residuals.csv` | per-asset residual diagnostics (skew, kurtosis, autocorrelation, Jarque–Bera) |
| `kramers.csv` | per-asset well/barrier, barrier height, escape rate, implied default probability |
| `backtest.csv`, `equity.png` | out-of-sample returns of each policy |

| config | what it does |
|---|---|
| `coursera_c3_dji.yaml` | Course 3 notebook, reproduced (log-OU, day units) |
| `coursera_c4_qed_dji.yaml` | Course 4 notebook, reproduced (QED, caps / 1e11) |
| `qed_dji.yaml` | research default: annual units, stationary signals, train ≤ 2015, test after |
| `gmr_spx.yaml` | GMR on 418 S&P 500 stocks (whole run takes about 3 s) |
| `yfinance_example.yaml` | fresh data from Yahoo |

## Layout

```
src/irlmarket/
  data/         loaders.py   CSV (with or without a date column) and yfinance
                calendar.py  NYSE trading calendar (holidays + unscheduled closures)
                signals.py   signal registry: log_sma, sma_gap, ma_crossover, momentum, ...
                dataset.py   PanelDataset (aligned y, z), train/test split, standardisation
  models/       base.py      DriftModel / PotentialModel interface
                log_ou.py    baseline: linear mean reversion in log-levels
                qed.py       GMR (Course 3 IRL model) and QED (Course 4)
  estimation/   covariance.py  isotropic / diagonal / equicorrelation / full, each with a closed-form MLE
                fit.py         profile likelihood, exact gradients, L-BFGS-B + Newton polish, SEs
                penalties.py   ridge; Kramers-rate regulariser (experimental)
  analysis/     kramers.py     wells, barriers, escape rates, default intensity over time
                diagnostics.py residual tests, predictive metrics (IC, hit rate, R²)
  strategies/   policies.py    long/short, long-only, max-Sharpe dollar-neutral, equal weight
                backtest.py    close-to-close backtest with linear costs
  params.py     ParamSpec / ParameterSpace: fix, bound or share any parameter (global | per_asset)
  config.py     typed YAML config;  pipeline.py: end-to-end run;  plotting.py;  simulation.py
configs/  experiments/  scripts/  tests/  docs/theory.md  notebooks/coursera/
```

The maths, with pointers into the code, is in [docs/theory.md](docs/theory.md).

## Extending

Each extension point is a registry or a subclass. Nothing else needs to change.

- **Signal:** a factory decorated with `@register("kind")` in `data/signals.py`. Its
  keyword arguments become YAML keys. It must use data up to t only (`tests/test_data.py`
  checks this for every registered signal).
- **Model:** subclass `DriftModel` (or `PotentialModel` for Kramers analysis) and
  implement `core_specs`, `drift` and `drift_jacobian`. Add it to `MODELS`. The
  gradient test in `tests/test_estimation.py` runs on every registered model.
- **Covariance structure:** a `FittedCovariance` subclass with a closed-form MLE,
  added to `COVARIANCES`. Block-by-sector or factor structures are natural next steps.
- **Policy:** a function `(mu, cov) -> weights` decorated with `@_register` in `strategies/policies.py`.
- **Parameter structure** needs no code. In the config, write e.g.
  `kappa: {sharing: per_asset}`, `g: {fixed: 0.0}` or `a: {bounds: [-1, 1]}`.

## Results

Every run's outputs are committed in [results/](results/). Out-of-sample performance
of the QED drift on the Dow 30 (trained 2010–2015, tested 2016 to April 2018, 5 bp costs):

![Out-of-sample equity curves, Dow 30](results/qed_dji/equity.png)

Model comparison on the same split ([model_comparison.csv](results/qed_dji/model_comparison.csv)):

| model | covariance | parameters | BIC | test log-lik gain / obs | test IC (t) |
|---|---|---|---|---|---|
| gmr | full | 470 | -277,618 | +3.8e-04 | 0.023 (2.3) |
| log_ou ¹ | full | 470 | -277,612 | +1.4e-04 | 0.011 (1.1) |
| qed | full | 471 | -277,609 | -3.2e-04 | 0.025 (2.6) |
| gmr | equicorrelation | 7 | -273,299 | +1.3e-04 | 0.024 (2.5) |
| log_ou ¹ | equicorrelation | 7 | -273,293 | -7.4e-05 | 0.014 (1.3) |
| qed | equicorrelation | 8 | -273,289 | +1.1e-05 | 0.027 (2.7) |

¹ no interior optimum: the data push κ → 0, where log-OU's parameters are not identified.

## Findings so far

Dow 30, 2010–2015 training period, 2016–2017 test period, unless stated otherwise.

1. **The Course 3 estimates were not the optimum.** On the same data, the fitter finds
   a higher likelihood (NLL −188 408.1 vs −188 403.9 at the notebook's
   values): κ = 0.0118/day, w₁₀ = +1.27, w₃₀ = −0.29. The opposite-signed weights act as a
   moving-average crossover, the same pattern found in Course 4, Part 3.
2. **No default barrier in blue chips.** A barrier needs θ − σ²/2 + w·z̄ < 0, i.e.
   volatility drag larger than expected growth. Fitted Dow intercepts are positive,
   so the QED potential has no barrier (the "complex roots" in Course 4, Part 2).
3. **Share parameters across stocks.** Per-stock a, κ, g improve the training fit but
   lose badly out of sample (test log-likelihood gain −2.4e-2 per observation, against
   +1.3e-4 for shared GMR). GMR has the best BIC for each covariance structure, and
   GMR with a full covariance has the best test likelihood (+3.8e-4).
4. **Short-term reversal is the robust signal.** In the S&P 500, the 10-day
   SMA gap has t = −23 in-sample. Out-of-sample IC is 0.008 (S&P 500, t = 1.6) to
   0.024–0.027 (Dow, t ≈ 2.5–2.7). But turnover is 40–55% a day, so a long/short
   strategy loses money after 5 bp costs.

## Caveats

- `dja_cap.csv` came without dates. Its `date` column was added with
  `scripts/add_nyse_dates.py` (NYSE trading days from 2010-01-04, giving 2010-01-04 to
  2018-04-09). Against the S&P file's real prices, the returns correlate 0.99 in every
  year from 2010 to 2013, and known events fall on the right days (sell-off
  2018-02-05, DowDuPont 2017-09-01). The notebooks' weekday dates drifted about 9
  days a year. The original file is kept as `data/raw/dja_cap_nodates.csv`.
- Market caps jump on corporate actions (e.g. the Dow–DuPont merger, Verizon 2014).
  Those jumps are not investable returns, so prefer total-return prices for backtests.
- The S&P file contains the constituents at one point in time, so it has survivorship bias.
- The Kramers-rate penalty is experimental: on the Dow it does not reach a verified
  optimum (the fit reports `converged=False`).

## Roadmap ideas

- Total-return prices and sector metadata.
- Sector-block covariance and sector-shared parameters (Course 3 suggestion).
- Calibrate the Kramers rate to CDS or rating-implied default intensities on names
  with real credit risk (high yield, financials in 2008).
- Rolling and expanding-window estimation, giving time-varying κ and default intensity.
- Compare against the PCA and absorption-ratio strategies from Course 2.
- Full IRL: recover the reward and policy (G-learning) instead of only the implied dynamics.
