"""Machine-learning demand model with exogenous inputs, forecast day-ahead.

Model: y_t = phi(y_{t-1}, f_{1,t-1}, ..., eps_t), learnt by gradient-boosted
trees (scikit-learn HistGradientBoostingRegressor). Unlike the ARMA models of
Part 6, external information (calendar, weather) is used from the start.

Inputs for target hour t
- lagged demand: y(t-1), y(t-2), y(t-24), y(t-168), and the mean of
  y(t-24 .. t-1), which tracks the recent level of use (occupancy);
- calendar: hour of day and day of week, known in advance;
- weather, in two variants:
  * "available": measured weather lagged 24 h (temperature at t-24 and the
    24 h heating degree-hours ending at t-24). Known at 00:00 on day D for
    every hour of day D, so the forecast is a real day-ahead forecast.
  * "weather t-1": the same weather lagged only 1 h, as written in the
    formula. Inside day D these hours are not yet measured at 00:00, so the
    observed values stand in for a perfect weather forecast; the scores are
    optimistic and show what weather information is worth at most.

Multi-step strategy: RECURSIVE, as for the ARMA models. One one-hour-ahead
model is used for all 24 steps; from step 2 on, y(t-1), y(t-2) and the
24 h mean contain the model's own earlier forecasts.

Protocol (Part 5): every day D is forecast at 00:00 from demand up to 23:00
on day D-1. Fitted once on train for validation, once on train + validation
for test, and refitted on all earlier hours for each walk-forward fold.
Outage hours are never used as training targets.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.features import heating_degree_hours

HOURS = 24
RANDOM_STATE = 0

DEMAND_LAGS = [1, 2, 24, 168]
#: Lags that fall inside day D for some step, so they are filled recursively.
RECURSIVE_LAGS = [k for k in DEMAND_LAGS if k < HOURS]
ROLLING_HOURS = 24
CALENDAR = ["hour", "dayofweek"]
CATEGORICAL = ["hour", "dayofweek"]

#: variant -> how many hours the measured weather is lagged.
WEATHER_LAG = {"available": 24, "weather t-1": 1}

#: Hyper-parameter grid, searched on validation only (test is scored once).
GRID = [
    {"loss": loss, "max_depth": depth, "max_iter": n, "learning_rate": 0.05,
     "min_samples_leaf": 40}
    for loss in ("squared_error", "absolute_error")
    for depth in (3, 6)
    for n in (200, 500)
]


#: Settings chosen on validation in step 31 (available-weather variant).
SELECTED = {"loss": "absolute_error", "max_depth": 6, "max_iter": 200,
            "learning_rate": 0.05, "min_samples_leaf": 40}


def model_name(variant: str) -> str:
    return f"Gradient boosting ({variant})"


def weather_frame(df: pd.DataFrame, lag_hours: int) -> pd.DataFrame:
    """Temperature and 24 h heating degree-hours, both lagged `lag_hours`."""
    grid = df["Temperature"].asfreq("h").interpolate(limit_direction="both")
    hdh = heating_degree_hours(grid)
    return pd.DataFrame({
        f"temperature_lag_{lag_hours}h": grid.shift(lag_hours),
        f"hdh_lag_{lag_hours}h": hdh.shift(lag_hours),
    })


def design(y: pd.Series, weather: pd.DataFrame) -> pd.DataFrame:
    """Every input for every hour of the grid of `y`, from observed demand.

    Used for training (one-step-ahead rows). Day-ahead forecasting replaces
    the lags that fall inside the forecast day with forecasts (see
    `day_ahead`).
    """
    X = pd.DataFrame({f"y_lag_{k}h": y.shift(k) for k in DEMAND_LAGS}, index=y.index)
    X[f"y_mean_{ROLLING_HOURS}h"] = y.shift(1).rolling(ROLLING_HOURS).mean()
    X["hour"] = y.index.hour
    X["dayofweek"] = y.index.dayofweek
    return X.join(weather.reindex(y.index))


def fit(X: pd.DataFrame, y: pd.Series, usable: pd.Series, params: dict):
    """Fit on the hours with a usable target and all inputs present."""
    ok = usable.reindex(y.index).fillna(False).to_numpy() & X.notna().all(axis=1).to_numpy()
    model = HistGradientBoostingRegressor(
        categorical_features=[X.columns.get_loc(c) for c in CATEGORICAL if c in X] or None,
        random_state=RANDOM_STATE, **params)
    return model.fit(X[ok], y[ok])


def day_ahead(model, X: pd.DataFrame, y: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    """Recursive 24-step forecast of each day in `days`, issued at 00:00.

    All days are forecast together, one step at a time. A buffer per day
    holds the 24 observed hours of day D-1 followed by the forecasts made so
    far for day D; the short lags and the 24 h mean are read from it.
    """
    days = pd.DatetimeIndex(days)
    yesterday = np.stack([y.loc[d - pd.Timedelta(hours=HOURS):d - pd.Timedelta(hours=1)]
                          .to_numpy() for d in days])
    buffer = np.concatenate([yesterday, np.full((len(days), HOURS), np.nan)], axis=1)
    rows = X.loc[[d + pd.Timedelta(hours=h) for d in days for h in range(HOURS)]]
    rows = rows.to_numpy().reshape(len(days), HOURS, -1).copy()
    col = {c: i for i, c in enumerate(X.columns)}
    for h in range(HOURS):
        now = HOURS + h            # position of the target hour in the buffer
        step = rows[:, h, :]
        for k in RECURSIVE_LAGS:
            if f"y_lag_{k}h" in col:
                step[:, col[f"y_lag_{k}h"]] = buffer[:, now - k]
        if f"y_mean_{ROLLING_HOURS}h" in col:
            step[:, col[f"y_mean_{ROLLING_HOURS}h"]] = buffer[:, now - ROLLING_HOURS:now].mean(axis=1)
        buffer[:, now] = np.clip(model.predict(pd.DataFrame(step, columns=X.columns)), 0, None)
    index = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days for h in range(HOURS)])
    return pd.Series(buffer[:, HOURS:].ravel(), index=index)


def tune(X: pd.DataFrame, y: pd.Series, usable: pd.Series, train_end: pd.Timestamp,
         val_days: pd.DatetimeIndex, actual: pd.Series, normaliser: float) -> pd.DataFrame:
    """Score every grid setting day-ahead on validation (fit on train)."""
    from src.evaluation import score

    rows = []
    for params in GRID:
        model = fit(X.loc[:train_end], y.loc[:train_end], usable, params)
        fc = day_ahead(model, X, y, val_days)
        rows.append({**params, **score(actual.reindex(fc.index), fc, normaliser)})
    return pd.DataFrame(rows).sort_values("MAE_kWh").reset_index(drop=True)


def linear_model(columns: list, loss: str):
    """Linear counterpart of the boosted model on the same inputs: hour and day
    of week one-hot encoded, the rest standardised. Squared loss = ridge
    (alpha 1), absolute loss = median (quantile 0.5) regression. Default
    settings, not tuned, so the comparison slightly favours boosting."""
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import QuantileRegressor, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    categorical = [c for c in CATEGORICAL if c in columns]
    numeric = [c for c in columns if c not in categorical]
    encode = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
                                ("num", StandardScaler(), numeric)])
    estimator = (Ridge(alpha=1.0) if loss == "squared_error"
                 else QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs"))
    return make_pipeline(encode, estimator)


def fit_linear(X: pd.DataFrame, y: pd.Series, usable: pd.Series, loss: str):
    """Fit `linear_model` on the same rows `fit` uses."""
    ok = usable.reindex(y.index).fillna(False).to_numpy() & X.notna().all(axis=1).to_numpy()
    return linear_model(list(X.columns), loss).fit(X[ok], y[ok])


def forward_selection(score_set, features: list) -> pd.DataFrame:
    """Greedy forward addition: start from no inputs, add at each step the
    feature that lowers validation MAE most, until all are in.

    `score_set(columns)` returns validation scores (MAE_kWh, nRMSE), used
    for the choice, and test scores (test_*), only reported. The empty set
    is the constant training median.
    """
    chosen, rows = [], [{"step": 0, "added": "(none: training median)",
                         **score_set([])}]
    remaining = list(features)
    while remaining:
        trial = {f: score_set(chosen + [f]) for f in remaining}
        best = min(trial, key=lambda f: trial[f]["MAE_kWh"])
        chosen.append(best)
        remaining.remove(best)
        rows.append({"step": len(chosen), "added": best, **trial[best]})
    table = pd.DataFrame(rows)
    for m in ("MAE_kWh", "nRMSE", "test_MAE_kWh", "test_nRMSE"):
        table[f"gain_{m}"] = -table[m].diff()
    return table


def importance(model, X: pd.DataFrame, y: pd.Series, usable: pd.Series) -> pd.Series:
    """Permutation importance (MAE increase, one-step-ahead) on the given rows."""
    from sklearn.inspection import permutation_importance

    ok = usable.reindex(y.index).fillna(False).to_numpy() & X.notna().all(axis=1).to_numpy()
    result = permutation_importance(model, X[ok], y[ok], scoring="neg_mean_absolute_error",
                                    n_repeats=5, random_state=RANDOM_STATE)
    return pd.Series(result.importances_mean, index=X.columns,
                     name="mae_increase_kWh").sort_values(ascending=False)
