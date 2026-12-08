"""Time axis of the raw files (dataset 266083, site in Tallinn, 59.44 N 24.75 E).

What the timestamps mean (checked against the sun in notebook 01):
- Every file labels its timestamps "+00:00", but the household data (demand,
  PV, price) is on **Estonian winter time, UTC+2, all year** (no summer time),
  and each label is the START of its hour. Because the clock never changes,
  there are no missing or doubled hours at the spring and autumn changes.
- The weather columns of Jul-Dec 2013 are on the same clock.
- The weather columns from 1 Jan 2014 on (training, forecast week and
  optimisation day) are on UTC+3: one hour late. The value labelled t belongs
  to the household hour t - 1 h.

The project keeps the household labels exactly as they are (pandas shows them
as UTC; read them as UTC+2) and moves the 2014+ weather one hour earlier.
Times in text and figures are given as "EET, UTC+2".

The missing row 2013-12-31 23:00 sits exactly where the weather clock jumps,
so it is most likely an artefact of joining the two weather blocks, not a
metering gap. The household data for that hour is not in the file, so it
stays missing.
"""

import numpy as np
import pandas as pd

from src.config import DATA_RAW

SITE_LAT, SITE_LON = 59.44, 24.75            # Tallinn
FILE_CLOCK_UTC_OFFSET_H = 2                  # labels are UTC+2, hour-start
TIME_LABEL = "EET, UTC+2"
FILES = ["266083_training.csv", "266083_forecast.csv", "266083_optimization.csv"]
WEATHER_COLUMNS = [
    "Temperature", "Pressure (hPa)", "Cloud_cover (%)", "Cloud_cover_low (%)",
    "Cloud_cover_mid (%)", "Cloud_cover_high (%)", "Wind_speed_10m (km/h)",
    "Shortwave_radiation (W/m²)", "direct_radiation (W/m²)", "diffuse_radiation (W/m²)",
    "direct_normal_irradiance (W/m²)",
]
#: From this label on, the weather is one hour late.
WEATHER_LATE_FROM = pd.Timestamp("2014-01-01 00:00", tz="UTC")
WEATHER_LATE_HOURS = 1


def read_raw(filename: str) -> pd.DataFrame:
    """A raw file as written, indexed by its timestamp labels."""
    df = pd.read_csv(DATA_RAW / filename)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.set_index("timestamp").sort_index()


def aligned_weather() -> pd.DataFrame:
    """Weather of all three files on the household clock.

    The files are joined first, so the shift carries across file boundaries
    (the last hour of the forecast week takes its weather from the first row
    of the optimisation file). The very last hour, 8 July 23:00, has no later
    row to take from and keeps the value of the hour before.
    """
    parts = [read_raw(f)[WEATHER_COLUMNS] for f in FILES]
    weather = pd.concat(parts)
    weather = weather[~weather.index.duplicated(keep="first")]
    grid = pd.date_range(weather.index.min(), weather.index.max(), freq="h")
    weather = weather.reindex(grid)
    late = weather.index >= WEATHER_LATE_FROM
    shifted = weather.shift(-WEATHER_LATE_HOURS, freq="h").reindex(grid)
    weather.loc[late] = shifted.loc[late]
    # the last hours have no later row: keep the value of the hour before
    # (only these rows; genuine gaps elsewhere stay missing)
    for t in grid[-WEATHER_LATE_HOURS:]:
        weather.loc[t] = weather.loc[t - pd.Timedelta(hours=WEATHER_LATE_HOURS)]
    return weather


def load(filename: str) -> pd.DataFrame:
    """A raw file with its weather columns moved onto the household clock."""
    df = read_raw(filename)
    df[WEATHER_COLUMNS] = aligned_weather().loc[df.index, WEATHER_COLUMNS].to_numpy()
    return df


# --- the check against the sun ------------------------------------------------

def sun_up_fraction(times: pd.DatetimeIndex, lat: float, lon: float,
                    shift_h: float) -> np.ndarray:
    """Share of each labelled hour with the sun above the horizon, when label t
    covers true UTC [t + shift_h, t + shift_h + 1). NOAA approximations."""
    frac = np.zeros(len(times))
    for s in np.linspace(0, 1, 7)[1:-1]:
        t = times + pd.to_timedelta(shift_h + s, unit="h")
        doy = t.dayofyear.to_numpy()
        hr = (t.hour + t.minute / 60).to_numpy()
        g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
        eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                        - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
        dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g)
               - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
               - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
        hour_angle = np.radians((hr * 60 + eot + 4 * lon) / 4 - 180)
        phi = np.radians(lat)
        sin_el = np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(hour_angle)
        frac += sin_el > np.sin(np.radians(-0.83))
    return frac / 5


def clock_offset(series: pd.Series, threshold: float = 0.0) -> dict:
    """Clock of a sun-driven series: the shift s (hours) for which 'value > 0'
    best matches 'sun up' at Tallinn, label t covering UTC [t + s, t + s + 1).
    s = -2 means the labels are UTC+2."""
    s = series.dropna()
    observed = (s > threshold).to_numpy()
    shifts = np.arange(-4, 4.01, 0.25)
    agree = np.array([((sun_up_fraction(s.index, SITE_LAT, SITE_LON, sh) > 0.25) == observed).mean()
                      for sh in shifts])
    j = int(agree.argmax())
    return {"shift_h": float(shifts[j]), "agreement": float(agree[j]),
            "agreement_if_true_UTC": float(agree[list(shifts).index(0.0)])}


def radiation(df: pd.DataFrame) -> pd.Series:
    """Global horizontal radiation from the complete columns (direct + diffuse)."""
    return df["direct_radiation (W/m²)"] + df["diffuse_radiation (W/m²)"]


def clock_check() -> pd.DataFrame:
    """Fitted clock of PV and of the weather, raw and aligned, month by month."""
    aligned = aligned_weather()
    rows = []
    for filename in FILES:
        raw = read_raw(filename)
        pv_col = "pv" if "pv" in raw else "pv_high"
        for month, idx in raw.groupby(raw.index.strftime("%Y-%m")).groups.items():
            part = raw.loc[idx]
            rows.append({
                "file": filename, "month": month,
                "PV_column": pv_col,
                "PV_clock_shift_h": clock_offset(part[pv_col], 0.005)["shift_h"],
                "weather_raw_shift_h": clock_offset(radiation(part))["shift_h"],
                "weather_aligned_shift_h": clock_offset(radiation(aligned.loc[idx]))["shift_h"],
                "weather_aligned_agreement": clock_offset(radiation(aligned.loc[idx]))["agreement"],
            })
    return pd.DataFrame(rows)
