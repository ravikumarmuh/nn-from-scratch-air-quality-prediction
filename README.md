# Predicting Air Quality with Neural Networks — from First Principles

A feedforward neural network predicting India's Air Quality Index (AQI) from
12 pollutant measurements — implemented entirely from scratch in NumPy,
matching a standard 3-layer architecture, and evaluated against the **real
CPCB AQI formula** rather than an arbitrary synthetic target.

**Test R² = 0.993** (RMSE 7.0), closely matching scikit-learn's own MLP
(R² = 0.991) on the identical architecture, and behind only a Random Forest
(R² = 0.997) — a result the report explains rather than just reports.

## Why this data setup is stronger than a typical synthetic dataset

India's AQI is not a measured quantity — it is **computed** from pollutant
concentrations via a documented CPCB (Central Pollution Control Board)
formula: a piecewise-linear sub-index per pollutant, with the composite AQI
equal to the *maximum* sub-index across seven regulated pollutants. This
project:

- Simulates physically-plausible, mutually correlated pollutant
  concentrations for 10 synthetic Indian cities over 300 days, with a shared
  latent "pollution intensity" factor and city/seasonal structure.
- Computes the **target AQI using the real, published CPCB breakpoint
  formula** applied to those concentrations (see
  [`synthetic_air_quality.py`](synthetic_air_quality.py) for the exact
  breakpoint tables and sourcing).
- Because the true target function is therefore *known exactly* (a
  documented nonlinear max-of-piecewise-linear-pieces function, not an
  unknown real-world quantity), the project includes a **structure-recovery
  analysis**: sweeping PM2.5 and directly comparing the trained network's
  response against the true CPCB sub-index curve — something not normally
  possible to check against real-world data.

Only the input pollutant concentrations are synthetic; the AQI formula is
real. Swapping in a real dataset (e.g. India's public `city_day.csv`
air-quality records) requires no code changes beyond the loader function
(`load_real_dataset_instead`).

## Results

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression | 21.41 | 17.03 | 0.939 |
| Random Forest | 4.66 | 3.68 | 0.997 |
| scikit-learn MLP (same architecture) | 8.05 | 6.27 | 0.991 |
| **From-scratch NN (this work)** | **7.01** | **5.38** | **0.993** |

Random Forest winning is expected, not a shortcoming: the true target is a
kink-heavy, axis-aligned function, which a tree ensemble's native splitting
structure matches more naturally than a smooth ReLU network. Linear
Regression's much larger gap directly quantifies how much of AQI's variance
is due to genuine nonlinearity (the max operator and breakpoint kinks) rather
than a simple weighted sum of pollutants. Full discussion in the report.

## Contents

- [`report.pdf`](report.pdf) / [`report.tex`](report.tex) — full write-up: CPCB formula, data generation methodology, architecture, backpropagation derivation, results, structure-recovery analysis, and discussion
- [`synthetic_air_quality.py`](synthetic_air_quality.py) — CPCB breakpoint tables, true-AQI computation, correlated concentration simulator, and the real-dataset drop-in loader
- [`nn_airquality.py`](nn_airquality.py) — EDA, the `MLPRegressorScratch` class (forward/backward/step), training with early stopping, baselines, structure-recovery sweep, and all figures
- [`figures/`](figures) — AQI trends, city distributions, correlation matrix, learning curves, predicted-vs-actual, baseline comparison, structure recovery

## Running it

```bash
pip install numpy pandas scikit-learn matplotlib
python nn_airquality.py
```

No internet access or GPU required.

## Author

Ravi Kumar — [homepage](https://sites.google.com/view/ravis-math-page-truthandbeauty)
