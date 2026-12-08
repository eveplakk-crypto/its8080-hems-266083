"""Missing-value handling for pv_mod1: deletion, univariate and multivariate.

Every method fills pv_mod1 from **pv_mod1 alone**: its own observed values at
other hours, plus the hour of day and day of year read from the timestamp.
No other column or file is an input: not `pv`, not pv_mod2 / pv_mod3, not the
weather. The multivariate methods are multivariate in pv_mod1's own history
(previous and next hour, same hour yesterday and tomorrow).

pv_mod1 is equal to the complete `pv` column wherever it is present, so `pv`
holds the true value behind every gap. It is used only to score the methods.
`sun_down` (from `pv` and radiation) is likewise a scoring reference, used
only for the impossible-value check and the plots; the night rule inside the
live methods is learnt from pv_mod1 only (`night_from_pv_mod1`).
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.preprocessing import StandardScaler

TARGET = "pv_mod1"
TRUTH = "pv"

#: pv_mod1 at other hours, used by the offline multivariate methods
#: (name -> shift in hours; negative = a later hour).
OWN_HOURS_OFFLINE = {"prev_1h": 1, "next_1h": -1, "prev_24h": 24, "next_24h": -24}
#: Past hours only, for the live model.
OWN_LAGS_LIVE = [1, 2, 24, 48]
#: Live night rule: the same hour on the last 14 days was always 0 (at least
#: 7 of them observed).
NIGHT_WINDOW_DAYS = 14
NIGHT_MIN_OBSERVED = 7

RANDOM_STATE = 0


def time_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Hour of day and day of year as sine/cosine pairs, so 23 h sits next to 0 h."""
    hour = 2 * np.pi * index.hour / 24
    doy = 2 * np.pi * index.dayofyear / 365.25
    return pd.DataFrame({"hour_sin": np.sin(hour), "hour_cos": np.cos(hour),
                         "doy_sin": np.sin(doy), "doy_cos": np.cos(doy)},
                        index=index)


def shifted(series: pd.Series, hours: int) -> pd.Series:
    """Value `hours` earlier (negative: later), by timestamp, not by row."""
    return series.shift(hours, freq="h").reindex(series.index)


def design_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """pv_mod1, pv_mod1 at the neighbouring hours and days, and time features.

    Everything comes from pv_mod1 and its timestamps. Where a neighbour is
    itself a gap it stays missing; the imputers handle that.
    """
    s = df[TARGET]
    own = pd.DataFrame({f"{TARGET}_{name}": shifted(s, h)
                        for name, h in OWN_HOURS_OFFLINE.items()}, index=df.index)
    return pd.concat([s, own, time_features(df.index)], axis=1)


# --- deletion ---------------------------------------------------------------

def listwise_deletion(df: pd.DataFrame) -> pd.Series:
    """Drop every hour where pv_mod1 is missing."""
    return df[TARGET].dropna()


# --- univariate -------------------------------------------------------------

def mean_imputation(df: pd.DataFrame) -> pd.Series:
    """Fill every gap with the overall mean of the observed values."""
    s = df[TARGET]
    return s.fillna(s.mean())


def linear_interpolation(df: pd.DataFrame) -> pd.Series:
    """Straight line between the neighbouring observed hours, using real time gaps."""
    return df[TARGET].interpolate(method="time", limit_direction="both")


# --- multivariate -----------------------------------------------------------

def knn_imputation(df: pd.DataFrame, k: int = 5) -> pd.Series:
    """Mean of the k hours whose neighbouring pv_mod1 values and time of
    day/year are most similar.

    Features are standardised first so PV (up to ~5 kWh) and the time
    features weigh alike; the target is put back on its own scale after.
    """
    X = design_matrix(df)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(X)
    filled = KNNImputer(n_neighbors=k, weights="distance").fit_transform(scaled)
    target = filled[:, 0] * scaler.scale_[0] + scaler.mean_[0]
    return pd.Series(target, index=df.index, name=TARGET).clip(lower=0)


def mice_imputation(df: pd.DataFrame) -> pd.Series:
    """Iterative (MICE-style) imputation with a tree model for each column.

    The columns are pv_mod1 and its own neighbouring hours and days, so each
    is filled from the others. Trees are used instead of the default linear
    model because PV is zero for every night hour and its link to the
    neighbouring hours depends on the time of day.
    """
    X = design_matrix(df)
    imputer = IterativeImputer(
        estimator=ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2,
                                      n_jobs=-1, random_state=RANDOM_STATE),
        max_iter=10, random_state=RANDOM_STATE)
    filled = imputer.fit_transform(X)
    return pd.Series(filled[:, 0], index=df.index, name=TARGET).clip(lower=0)


METHODS = {
    "Listwise deletion": ("Deletion", listwise_deletion),
    "Mean imputation": ("Univariate", mean_imputation),
    "Linear interpolation": ("Univariate", linear_interpolation),
    "KNN imputation (k=5)": ("Multivariate", knn_imputation),
    "MICE (Extra Trees)": ("Multivariate", mice_imputation),
}


def evaluate(df: pd.DataFrame, results: dict) -> pd.DataFrame:
    """Score each method on the missing hours and on the whole series."""
    missing = df[TARGET].isna()
    truth = df[TRUTH]
    rows = []
    for name, series in results.items():
        family = METHODS[name][0]
        row = {"family": family, "method": name, "n": int(series.size),
               "mean": series.mean(), "std": series.std(),
               "total": series.sum()}
        if family == "Deletion":
            row.update(MAE=np.nan, RMSE=np.nan, bias=np.nan, R2=np.nan)
        else:
            err = series[missing] - truth[missing]
            row.update(
                MAE=err.abs().mean(),
                RMSE=np.sqrt((err ** 2).mean()),
                bias=err.mean(),
                R2=1 - (err ** 2).sum()
                / ((truth[missing] - truth[missing].mean()) ** 2).sum())
        rows.append(row)
    rows.append({"family": "Reference", "method": "True values (pv)",
                 "n": int(truth.size), "mean": truth.mean(),
                 "std": truth.std(), "total": truth.sum()})
    return pd.DataFrame(rows).set_index("method")


def sun_down(df: pd.DataFrame) -> pd.Series:
    """REFERENCE for scoring only: hours when the sun is down, i.e. radiation
    is 0 and, in that month, the true `pv` was never above 0 at that hour.

    Uses `pv` and radiation, so it is never an input to any imputation; it
    serves the impossible-value check and the plots.
    """
    radiation = df["direct_radiation (W/m²)"] + df["diffuse_radiation (W/m²)"]
    never_produces = (df[TRUTH].groupby([df.index.month, df.index.hour])
                      .transform("max") == 0)
    return never_produces & (radiation == 0)


def impute_all(df: pd.DataFrame) -> dict:
    """Run every method on pv_mod1 and return the resulting series."""
    return {name: func(df) for name, (_, func) in METHODS.items()}


def distribution_summary(df: pd.DataFrame, results: dict) -> pd.DataFrame:
    """Numerical summary of each imputed data set next to the true PV series.

    Each row describes a whole series (all hours it contains), so the rows
    can be compared directly with the `pv` reference row.
    """
    series = {"True values (pv)": df[TRUTH], **results}
    rows = []
    for name, s in series.items():
        s = s.dropna()
        q = s.quantile([0.25, 0.50, 0.75])
        rows.append({
            "method": name, "n": int(s.size), "mean": s.mean(),
            "variance": s.var(), "std": s.std(), "min": s.min(),
            "p25": q.loc[0.25], "median": q.loc[0.50], "p75": q.loc[0.75],
            "max": s.max(), "skew": s.skew(), "kurtosis": s.kurt(),
            "n_zeros": int((s == 0).sum()), "total": s.sum(),
        })
    return pd.DataFrame(rows).set_index("method")


# --- live (causal) methods --------------------------------------------------
# Each value at hour t is filled using only pv_mod1 up to t and the weather
# at t, as a system cleaning data on arrival would have to.

def live_forward_fill(df: pd.DataFrame) -> pd.Series:
    """Repeat the last observed value."""
    return df[TARGET].ffill()


def live_same_hour(df: pd.DataFrame) -> pd.Series:
    """Value at the same hour on the last day it was observed."""
    s = df[TARGET]
    return s.fillna(s.groupby(df.index.hour).ffill())


def live_hour_mean(df: pd.DataFrame) -> pd.Series:
    """Mean of all past observed values at this hour of day."""
    s = df[TARGET]
    past = s.groupby(df.index.hour).transform(
        lambda x: x.expanding().mean().shift(1))
    return s.fillna(past)


def live_own_history_model(df: pd.DataFrame, min_train_hours: int = 24 * 7) -> pd.Series:
    """Extra Trees on pv_mod1's own past (1, 2, 24 and 48 hours earlier) and
    time features, retrained at the start of each month on earlier hours only.

    The lags come from the last observed value at or before each lagged hour,
    so nothing after hour t is used. Until enough history exists (the first
    month), gaps fall back to the same hour on the last observed day.
    """
    s = df[TARGET]
    known = s.ffill()
    X = pd.concat([pd.DataFrame({f"{TARGET}_lag_{k}h": shifted(known, k) for k in OWN_LAGS_LIVE},
                                index=df.index),
                   time_features(df.index)], axis=1)
    month = df.index.tz_convert(None).to_period("M")
    predicted = pd.Series(np.nan, index=df.index)
    for period in month.unique():
        current = month == period
        train = (df.index < df.index[current][0]) & s.notna().to_numpy()
        gaps = current & s.isna().to_numpy()
        if train.sum() < min_train_hours or not gaps.any():
            continue
        model = ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2,
                                    n_jobs=-1, random_state=RANDOM_STATE)
        model.fit(X[train], s[train])
        predicted[gaps] = model.predict(X[gaps])
    return s.fillna(predicted).fillna(live_same_hour(df))


def night_from_pv_mod1(df: pd.DataFrame) -> pd.Series:
    """Night, learnt live from pv_mod1 only: at this hour of day, every
    observed pv_mod1 value of the last 14 days was 0 (at least 7 observed)."""
    s = df[TARGET]
    past_max = s.groupby(df.index.hour).transform(
        lambda x: x.shift(1).rolling(NIGHT_WINDOW_DAYS, min_periods=NIGHT_MIN_OBSERVED).max())
    return (past_max == 0).rename("night")


def with_sun_down_rule(df: pd.DataFrame, series: pd.Series) -> pd.Series:
    """Set filled values to 0 in hours that pv_mod1's own recent history
    marks as night."""
    filled = series.copy()
    filled[df[TARGET].isna() & night_from_pv_mod1(df)] = 0.0
    return filled


LIVE_METHODS = {
    "Forward fill": ("Univariate", live_forward_fill),
    "Same hour, last observed day": ("Univariate", live_same_hour),
    "Past mean at this hour": ("Univariate", live_hour_mean),
    "Own-history model, past data only": ("Multivariate", live_own_history_model),
}


def impute_live(df: pd.DataFrame) -> dict:
    """Run every live method on pv_mod1, each followed by the sun-down rule."""
    return {name: with_sun_down_rule(df, func(df))
            for name, (_, func) in LIVE_METHODS.items()}


def evaluate_live(df: pd.DataFrame, results: dict) -> pd.DataFrame:
    """Error on the missing hours for each live method, with offline linear
    interpolation as the (non-live) reference."""
    missing = df[TARGET].isna()
    truth = df[TRUTH][missing]
    series = {name: (LIVE_METHODS[name][0], s) for name, s in results.items()}
    series["Linear interpolation (offline reference)"] = (
        "Reference", linear_interpolation(df))
    rows = []
    for name, (family, s) in series.items():
        err = s[missing] - truth
        rows.append({"family": family, "method": name,
                     "n_filled": int(s[missing].notna().sum()),
                     "MAE": err.abs().mean(),
                     "RMSE": np.sqrt((err ** 2).mean()),
                     "bias": err.mean(), "total": s.sum()})
    return pd.DataFrame(rows).set_index("method")
