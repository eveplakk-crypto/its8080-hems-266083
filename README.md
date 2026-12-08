# HEMS demand forecasting — dataset 266083

ITS8080 Energy Data Science project. One household with rooftop PV: hourly electricity demand, PV output, price and
weather from 1 July 2013 to 7 July 2014. The project goes from data cleaning to a **day-ahead forecast of hourly
demand** that a home energy management system (battery + PV) could plan with.

**Time axis.** The site is in Tallinn. The files label every timestamp `+00:00`, but checked against the sun, the
household data (demand, PV, price) is on **Estonian winter time, UTC+2, all year**, and each label is the start of
its hour. All times in the project are given in this clock (EET, UTC+2). The weather from 1 January 2014 on was
delivered one hour late (UTC+3); `src/timeaxis.py` moves it onto the household clock when the files are loaded
(notebook 01).

## Notebooks

One notebook per part, in `notebooks/`. Each one runs on its own: it loads the training data itself, and the only
cross-part input (Part 8 compares against the Part 6 scores) is computed on the spot if Part 6 has not been run.
The project conclusions are at the end of notebook 9.

| Part | Notebook | Content |
|---|---|---|
| 1 | [`01_data_exploration.ipynb`](notebooks/01_data_exploration.ipynb) · [nbviewer](https://nbviewer.org/github/eveplakk-crypto/its8080-hems-266083/blob/main/notebooks/01_data_exploration.ipynb) | Data loading, quality checks, decomposition and profiles of demand, PV and price |
| 2 | [`02_missing_values.ipynb`](notebooks/02_missing_values.ipynb) · [nbviewer](https://nbviewer.org/github/eveplakk-crypto/its8080-hems-266083/blob/main/notebooks/02_missing_values.ipynb) | Missing values in `pv_mod1`: deletion, univariate and multivariate imputation, live (causal) alternatives |
| 3 | [`03_demand_and_weather.ipynb`](notebooks/03_demand_and_weather.ipynb) · [nbviewer](https://nbviewer.org/github/eveplakk-crypto/its8080-hems-266083/blob/main/notebooks/03_demand_and_weather.ipynb) | Demand and weather: statistics, driver ranking, distributions and transformations |
| 4 | [`04_features.ipynb`](notebooks/04_features.ipynb) · [nbviewer](https://nbviewer.org/github/eveplakk-crypto/its8080-hems-266083/blob/main/notebooks/04_features.ipynb) | Lag, calendar and weather features; availability at prediction time; feature ranking |
| 5 | [`05_evaluation_protocol.ipynb`](notebooks/05_evaluation_protocol.ipynb) · [nbviewer](https://nbviewer.org/github/eveplakk-crypto/its8080-hems-266083/blob/main/notebooks/05_evaluation_protocol.ipynb) | Evaluation protocol (time-ordered split, walk-forward), MAE and nRMSE, baselines |
| 6 | [`06_arma_models.ipynb`](notebooks/06_arma_models.ipynb) · [nbviewer](https://nbviewer.org/github/eveplakk-crypto/its8080-hems-266083/blob/main/notebooks/06_arma_models.ipynb) | Stationarity (ADF + KPSS), ACF/PACF, ARMA-family models, SARIMAX with hour of day |
| 7 | [`07_forecast_week.ipynb`](notebooks/07_forecast_week.ipynb) · [nbviewer](https://nbviewer.org/github/eveplakk-crypto/its8080-hems-266083/blob/main/notebooks/07_forecast_week.ipynb) | Out-of-sample rolling 7-day forecast with the Task 8 and Task 9 models (recursive) and the multi-output ridge, error by horizon, best model vs seasonal naive per day, 80 % prediction intervals |
| 8 | [`08_ml_model.ipynb`](notebooks/08_ml_model.ipynb) · [nbviewer](https://nbviewer.org/github/eveplakk-crypto/its8080-hems-266083/blob/main/notebooks/08_ml_model.ipynb) | ML model with exogenous inputs (gradient boosting): tuning, improvement per feature, failed configuration, model vs features |
| 9 | [`09_storage_optimization.ipynb`](notebooks/09_storage_optimization.ipynb) · [nbviewer](https://nbviewer.org/github/eveplakk-crypto/its8080-hems-266083/blob/main/notebooks/09_storage_optimization.ipynb) | From forecast to decision: cost-optimal 24 h battery schedule (Pyomo MILP), PV low vs high, cost of the forecast error, lower RMSE vs better decision; project conclusions |

Main results: the gradient-boosting model (Part 8) has the lowest MAE of all models (validation 0.186 kWh, test
0.155 kWh, against 0.221 / 0.187 for the multi-output ridge), but on nRMSE it does not beat the ridge (validation
0.648 vs 0.647). Its gain comes mostly from the absolute-error loss combined with trees, not from new features; of the
weather, only the 24 h-lagged temperature helps, a little. In the forecasting pipeline (Part 7) it is the best model, fixed on
validation: on the out-of-sample week (1–7 July 2014) it has the lowest nRMSE of all forecasts (0.520; ridge 0.541,
SARIMAX 0.557) but loses to "same hour yesterday" on 4–6 July, when the household appears to have been away. In the battery optimisation (Part 9), the gradient-boosting forecast error costs
the household 2.5–2.9 cents on 8 July, about 11–15 % of what the battery saves, and in a third of model pairs a lower
RMSE gave a costlier battery decision.

## Run it

Tested with **Python 3.14.0**.

```bash
git clone https://github.com/eveplakk-crypto/its8080-hems-266083.git
cd its8080-hems-266083
python3.14 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# run every notebook in order (about 15 minutes in total)
for nb in notebooks/0*.ipynb; do
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=1800 "$nb"
done

# or open them interactively
jupyter lab notebooks/
```

The same steps also run without Jupyter:

```bash
python main.py       # every step, 1–38
python forecast.py   # only the out-of-sample 7-day forecast (about 2 minutes)
```

## Reproducibility

- **Pinned versions** in `requirements.txt`.
- **Fixed random seed:** `SEED = 0` in `src/config.py`; `set_seeds()` fixes the Python, NumPy and hash seeds, and every
  scikit-learn estimator and random sample gets `random_state=0`.
- **Only raw data is committed** (`data/raw/`). Everything in `data/processed/` and `outputs/` is regenerated by the
  notebooks; the figures are also embedded in them.
- Checked by running the notebook from a fresh copy in a new virtual environment: no errors, and every result table
  matched the original run (differences at most 1e-16, from floating-point summation order).

## Layout

```
data/raw/          the three source CSV files (training, forecast week, optimization day)
data/processed/    derived datasets (regenerated, git-ignored)
notebooks/         01_…09_*.ipynb — one notebook per part, each runs on its own
src/               the code: cleaning, features, models, evaluation, forecasting pipeline
main.py            runs every step without Jupyter
forecast.py        runs only the out-of-sample forecasting pipeline
outputs/figures/   exported charts (regenerated, git-ignored)
outputs/tables/    exported tables (regenerated, git-ignored)
PROJECT_PLAN.md    project plan and data-science lifecycle notes
```
