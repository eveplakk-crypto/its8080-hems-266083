"""Task 11: from demand forecast to battery decision.

1. Forecast demand for 1-8 July 2014 day by day (each day at 00:00 from data
   up to 23:00 the day before) with four models: gradient boosting (Part 8),
   multi-output ridge and SARIMAX + hour (Part 7), seasonal naive 24 h.
2. Optimise the battery for 8 July (266083_optimization.csv) with the
   gradient-boosting forecast, for the PV-low and PV-high profiles.
3. Cost of forecast error: plan with the forecast, then pay the bill the
   actual demand produces, against the plan made with the actual demand.
4. RMSE vs decision quality: the same comparison for every model and day.
"""

import numpy as np
import pandas as pd

from src import ml_models as ml
from src import multi_output
from src import optimization as opt
from src import pipeline as pl
from src.features import lag

OPTIMISATION_FILE = "266083_optimization.csv"
OPT_DAY = "2014-07-08"
GB = "Gradient boosting"
MODELS = [GB, "Multi-output ridge", "SARIMAX + hour", "Seasonal naive 24 h"]
PV_CASES = {"PV low": "pv_low", "PV high": "pv_high"}


def load_all() -> dict:
    """The three raw files and the cleaned demand history."""
    train, week, day = (pl.load(pl.TRAINING_FILE), pl.load(pl.FORECAST_FILE),
                        pl.load(OPTIMISATION_FILE))
    y_train, _ = pl.clean_demand(train, pl.TRAINING_FILE)
    y_future = pd.concat([pl.clean_demand(week, pl.FORECAST_FILE)[0],
                          pl.clean_demand(day, OPTIMISATION_FILE)[0]])
    return {"train": train, "week": week, "day": day, "y_train": y_train, "y_future": y_future}


def gradient_boosting_rolling(data: dict) -> pd.Series:
    """Part 8 model, refitted each day on all hours before it, forecast at 00:00."""
    y_all = pd.concat([data["y_train"], data["y_future"]])
    y_in = pl.model_input(y_all)
    temperature = pd.concat([data[k]["Temperature"] for k in ("train", "week", "day")])
    X = ml.design(y_in, ml.weather_frame(temperature.to_frame(), ml.WEATHER_LAG["available"]))
    usable = y_all.notna()
    pieces = []
    for day in pd.DatetimeIndex(data["y_future"].index.floor("D").unique()):
        end = day - pd.Timedelta(hours=1)
        model = ml.fit(X.loc[:end], y_in.loc[:end], usable, ml.SELECTED)
        pieces.append(ml.day_ahead(model, X, y_in, pd.DatetimeIndex([day])))
    return pd.concat(pieces)


def forecasts(data: dict) -> pd.DataFrame:
    """Actual demand and every model's day-ahead forecast, 1-8 July."""
    history, future = pl.model_input(data["y_train"]), pl.model_input(data["y_future"])
    combined = pd.concat([history, future])
    out = pd.DataFrame({
        "actual": data["y_future"],
        GB: gradient_boosting_rolling(data),
        "Multi-output ridge": multi_output.rolling_forecast(history, future),
        "SARIMAX + hour": pl.rolling_forecast(history, future),
        "Seasonal naive 24 h": lag(combined, 24).loc[future.index],
    })
    return out


def cases(data: dict) -> list:
    """(name, PV, price) for every day to optimise: 1-7 July with the measured
    PV, and 8 July with the PV-low and PV-high profiles."""
    week = data["week"]
    out = [(f"{d:%a %d %b}", week.loc[str(d.date()), "pv"], week.loc[str(d.date()), "Price"])
           for d in pd.DatetimeIndex(week.index.floor("D").unique())]
    day = data["day"]
    out += [(f"Tue 08 Jul, {name}", day[col], day["Price"]) for name, col in PV_CASES.items()]
    return out


def evaluate_case(fc: pd.DataFrame, pv: pd.Series, price: pd.Series,
                  gamma: float = opt.GAMMA) -> tuple[pd.DataFrame, dict]:
    """Plan with each forecast and with the actual demand; price each plan
    against the actual demand. Regret = realised cost - perfect-plan cost."""
    actual = fc.loc[pv.index, "actual"]
    perfect, perfect_cost = opt.optimise(actual, pv, price, gamma)
    plans = {"Perfect forecast": perfect}
    rows = []
    for model in MODELS:
        forecast = fc.loc[pv.index, model]
        plan, planned = opt.optimise(forecast, pv, price, gamma)
        plans[model] = plan
        real = opt.realised_cost(plan, actual, gamma)
        error = forecast - actual
        rows.append({"model": model, "RMSE_kWh": float(np.sqrt((error ** 2).mean())),
                     "MAE_kWh": float(error.abs().mean()), "bias_kWh": float(error.mean()),
                     "planned_cost_EUR": planned, "realised_cost_EUR": real["cost_EUR"],
                     "perfect_cost_EUR": perfect_cost,
                     "regret_EUR": real["cost_EUR"] - perfect_cost,
                     "max_import_kW": real["max_import_kW"],
                     "hours_adjusted": real["hours_adjusted"],
                     "no_battery_cost_EUR": opt.no_battery_cost(actual, pv, price, gamma)})
    return pd.DataFrame(rows), plans


def discordant_pairs(table: pd.DataFrame, tolerance_eur: float = 1e-4) -> pd.DataFrame:
    """Within each case, every pair where the model with the LOWER RMSE has
    the HIGHER regret (by more than `tolerance_eur`)."""
    rows = []
    for case, g in table.groupby("case", sort=False):
        for _, a in g.iterrows():
            for _, b in g.iterrows():
                if a["RMSE_kWh"] < b["RMSE_kWh"] and a["regret_EUR"] > b["regret_EUR"] + tolerance_eur:
                    rows.append({"case": case, "lower_RMSE_model": a["model"],
                                 "its_RMSE": a["RMSE_kWh"], "its_regret_EUR": a["regret_EUR"],
                                 "higher_RMSE_model": b["model"], "their_RMSE": b["RMSE_kWh"],
                                 "their_regret_EUR": b["regret_EUR"]})
    return pd.DataFrame(rows)


def gamma_sensitivity(actual: pd.Series, day: pd.DataFrame,
                      gammas=(0.0, 0.8, 1.0)) -> pd.DataFrame:
    """Perfect-forecast plan for 8 July under different selling prices."""
    rows = []
    for name, col in PV_CASES.items():
        for g in gammas:
            plan, cost = opt.optimise(actual, day[col], day["Price"], g)
            surplus = (plan["pv_kW"] - plan["demand_kW"]).clip(lower=0)
            grid_charge = (plan["charge_kW"] - surplus).clip(lower=0)
            rows.append({"PV case": name, "gamma": g, "cost_EUR": cost,
                         "no_battery_cost_EUR": opt.no_battery_cost(actual, day[col], day["Price"], g),
                         "export_kWh": plan["export_kW"].sum(),
                         "curtailed_kWh": plan["curtailed_kW"].sum(),
                         "charged_from_grid_kWh": float(grid_charge.sum()),
                         "battery_throughput_kWh": plan["discharge_kW"].sum()})
    return pd.DataFrame(rows)
