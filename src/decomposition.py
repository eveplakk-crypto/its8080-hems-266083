"""Additive decomposition of hourly demand: Yt = Tt + St + Rt.

Demand is hourly with a strong daily cycle and a weaker weekly one, so the
seasonal part is estimated with MSTL for both periods and St is their sum.
The training set covers a single year, so the annual swing cannot be
separated as a seasonal component and ends up in the trend.

The decomposition is additive because Demand contains exact zeros, which
rule out a log (multiplicative) model.
"""

import pandas as pd
from statsmodels.tsa.seasonal import MSTL

#: Seasonal periods in hours: daily and weekly.
PERIODS = (24, 168)


def regular_hourly(series: pd.Series) -> tuple[pd.Series, pd.DatetimeIndex]:
    """Reindex onto a complete hourly grid, linearly filling any gaps.

    Returns the filled series and the timestamps that were filled, so that
    callers can blank them out again afterwards.
    """
    full = pd.date_range(series.index.min(), series.index.max(), freq="h")
    filled_at = full.difference(series.index)
    regular = series.reindex(full).interpolate(method="time")
    return regular, filled_at


def decompose(series: pd.Series, periods=PERIODS) -> pd.DataFrame:
    """Split a series into trend (Tt), seasonality (St) and residuals (Rt).

    Uses non-robust MSTL: demand spikes are real consumption, and robust
    weights would pull Tt towards the median and leave Rt with a positive
    mean. Individual seasonal components are kept alongside St.
    Rows that were interpolated to fill the grid are flagged in `filled`.
    """
    regular, filled_at = regular_hourly(series)
    result = MSTL(regular, periods=periods).fit()

    seasonal = result.seasonal
    out = pd.DataFrame({
        "Yt": regular,
        "Tt": result.trend,
        "St": seasonal.sum(axis=1),
        "Rt": result.resid,
    })
    for col in seasonal.columns:
        out[f"St_{col.removeprefix('seasonal_')}h"] = seasonal[col]
    out["filled"] = out.index.isin(filled_at)
    out.index.name = series.index.name
    return out


def variance_shares(components: pd.DataFrame) -> pd.Series:
    """Variance of each component relative to the variance of Yt."""
    var_y = components["Yt"].var()
    return components[["Tt", "St", "Rt"]].var() / var_y


def seasonal_strength(components: pd.DataFrame) -> float:
    """Fs = max(0, 1 - Var(Rt) / Var(St + Rt)), after Hyndman & Athanasopoulos."""
    detrended = components["St"] + components["Rt"]
    return max(0.0, 1 - components["Rt"].var() / detrended.var())


def trend_strength(components: pd.DataFrame) -> float:
    """Ft = max(0, 1 - Var(Rt) / Var(Tt + Rt))."""
    deseasoned = components["Tt"] + components["Rt"]
    return max(0.0, 1 - components["Rt"].var() / deseasoned.var())


# --- classical additive decomposition (Task 2.1) -----------------------------
#: One seasonal period for the classical method: the daily cycle (24 h), the
#: dominant one in the autocorrelation. A weekly period (168 h) was checked
#: and adds little seasonal variance.
CLASSICAL_PERIOD = 24


def centred_moving_average(series: pd.Series, period: int) -> pd.Series:
    """Step 1, trend: the 2 x m centred moving average for an even period m.

    T_t = (0.5 y_{t-m/2} + y_{t-m/2+1} + ... + y_{t+m/2-1} + 0.5 y_{t+m/2}) / m,
    so every hour of the cycle gets equal weight and the window is centred on
    t. The first and last m/2 hours have no full window and stay missing.
    """
    import numpy as np
    weights = np.r_[0.5, np.ones(period - 1), 0.5] / period
    return series.rolling(period + 1, center=True).apply(lambda w: float(w @ weights), raw=True)


def classical_decompose(series: pd.Series, period: int = CLASSICAL_PERIOD
                        ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Classical additive decomposition, Yt = Tt + St + Rt, step by step.

    1. Tt: 2 x m centred moving average (removes the cycle of length m).
    2. Dt = Yt - Tt: the detrended series.
    3. Seasonal index: the mean of Dt at each position in the cycle (hour of
       day for m = 24), then centred so the m indices sum to zero.
    4. St: the seasonal index repeated for every cycle.
    5. Rt = Yt - Tt - St.

    Returns the components (with Dt and a `filled` flag) and a table of the
    seasonal index (raw mean, centred index, number of cycles averaged).
    """
    regular, filled_at = regular_hourly(series)
    trend = centred_moving_average(regular, period)
    detrended = regular - trend
    position = regular.index.hour if period == 24 else (
        regular.index.dayofweek * 24 + regular.index.hour)
    grouped = detrended.groupby(position)
    index = pd.DataFrame({"raw_mean_Dt": grouped.mean(), "cycles": grouped.count()})
    index["seasonal_index"] = index["raw_mean_Dt"] - index["raw_mean_Dt"].mean()
    index.index.name = "hour" if period == 24 else "hour_of_week"
    seasonal = pd.Series(index["seasonal_index"].reindex(position).to_numpy(), index=regular.index)
    out = pd.DataFrame({"Yt": regular, "Tt": trend, "Dt": detrended, "St": seasonal,
                        "Rt": regular - trend - seasonal})
    out["filled"] = out.index.isin(filled_at)
    out.index.name = series.index.name
    return out, index


def monthly_seasonality(components: pd.DataFrame) -> pd.DataFrame:
    """How strong the daily cycle is in each month.

    - daily_swing_kWh: max - min of the month's mean detrended profile by hour;
    - Fs: seasonal strength within the month, 1 - Var(Rt) / Var(St + Rt);
    - mean_demand_kWh for context.
    """
    c = components.dropna(subset=["Tt"])
    rows = {}
    for month, g in c.groupby(c.index.strftime("%Y-%m")):
        profile = g["Dt"].groupby(g.index.hour).mean()
        rows[month] = {"daily_swing_kWh": profile.max() - profile.min(),
                       "Fs": max(0.0, 1 - g["Rt"].var() / (g["St"] + g["Rt"]).var()),
                       "mean_demand_kWh": g["Yt"].mean()}
    return pd.DataFrame(rows).T
