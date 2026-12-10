"""Build the final, shortened project report (ITS8080, dataset 266083).

    .venv/bin/python report/build_final_report.py

Writes report/ITS8080_report_final.docx: Times New Roman 12 pt, left-aligned,
line spacing 1.08, A4. Figures and tables are numbered automatically; text
refers to them as {F:key} / {T:key}, and the build fails if any figure or
table is never referred to.
"""

import re
import sys
from pathlib import Path

import docx
import pandas as pd
from docx.enum.section import WD_ORIENT  # noqa: F401
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
ASSETS = ROOT / "report" / "assets"
REPORT_FIG = ROOT / "outputs" / "report_figures"
sys.path.insert(0, str(ROOT / "report"))
from make_report_figures import PRINT_CM  # noqa: E402
OUT = ROOT / "report" / "ITS8080_report_final.docx"
FONT = "Times New Roman"
REPO = "https://github.com/eveplakk-crypto/its8080-hems-266083"
NBVIEWER = "https://nbviewer.org/github/eveplakk-crypto/its8080-hems-266083/tree/main/notebooks/"

BLOCKS = []        # ("H", text) | ("P", text) | ("B", text) bullet | ("F", key, path, width_cm, caption)
                   # | ("T", key, rows, caption, widths) | ("BREAK",)


def H(text):
    BLOCKS.append(("H", text))


def P(text):
    BLOCKS.append(("P", text))


def B(text):
    BLOCKS.append(("B", text))


def F(key, path, width, caption):
    """A figure. Analysis figures come from outputs/report_figures, redrawn
    by make_report_figures.py at their printed width with 12 pt text."""
    path = Path(path)
    if path.parent == FIG:
        assert path.name in PRINT_CM, f"{path.name} is not drawn by make_report_figures.py"
        slot = PRINT_CM[path.name][0]
        path = REPORT_FIG / path.name
        assert path.exists(), f"run report/make_report_figures.py first ({path.name} missing)"
        # Place the image at its drawn size (300 dpi) so that its 12 pt text
        # stays 12 pt; only a figure wider than its slot is scaled down.
        with Image.open(path) as im:
            width = min(slot, im.width / 300 * 2.54)
    BLOCKS.append(("F", key, path, width, caption))


def T(key, rows, caption, widths=None):
    BLOCKS.append(("T", key, rows, caption, widths))


# ==================================================================================
# CONTENT
# ==================================================================================

raw = pd.read_csv(ROOT / "data" / "raw" / "266083_training.csv")

# --- 1 Introduction ---------------------------------------------------------------
H("1 The problem and how this report solves it")
P("A household in Tallinn has rooftop solar panels (PV) and buys electricity at an hourly market price. The "
  "goal of a home energy management system (HEMS) is to lower the household's electricity bill and to use as "
  "much of its own solar power as possible. With a home battery, the system can store cheap or solar energy "
  "and use it later, when electricity is expensive.")
P("To plan the battery for tomorrow, the system must know, for every hour of the next day, the electricity "
  "price, the solar production and how much electricity the household will use. In this project the price and "
  "the solar production are given. **The real problem is therefore to forecast tomorrow's demand well enough "
  "to make good battery decisions, and to find out what forecast errors cost the household.**")
P("The project solves this step by step in eleven assignments ({T:roadmap}). The first tasks make sure the "
  "data is understood and clean, the middle tasks build and test forecasting models in a fair way, and the "
  "last task uses the best forecast to plan the battery.")
T("roadmap", [
    ["Task", "What it adds to the solution", "Section"],
    ["1–2", "Understand the data and how household demand behaves", "2, 3"],
    ["3–4", "Plan the work and show the data clearly", "4, 5"],
    ["5", "Find and repair problems in the PV data", "6"],
    ["6", "Build inputs (features) that are known when the forecast is made", "7"],
    ["7", "Fix a fair test and simple baselines that any model must beat", "8"],
    ["8–9", "Build statistical and machine-learning forecasting models", "9, 10"],
    ["10", "Forecast a new week, day by day, with uncertainty", "11"],
    ["11", "Use the forecast to plan the battery and price the forecast error", "12"],
], "How the eleven tasks lead from the data to the battery plan.", [1.5, 11.5, 2.5])
P("The data comes in three files: a training file with one year of hourly data (1 July 2013 – 30 June 2014, "
  "8,759 hours), a forecast file with the following week (1–7 July 2014) and an optimisation file with one "
  "day (8 July 2014). All code and notebooks are in the project repository; every number in this report can "
  "be reproduced from them.")

# --- 2 Data -------------------------------------------------------------------------
H("2 Understanding the data (Task 1)")
dd_rows = [["Variable", "Unit", "Range", "Mean", "Missing hours"]]
spec = [("Demand", "Demand", "kWh"), ("PV production (pv)", "pv", "kWh"), ("pv_mod1", "pv_mod1", "kWh"),
        ("pv_mod2", "pv_mod2", "kWh"), ("pv_mod3", "pv_mod3", "kWh"), ("Price", "Price", "€/kWh"),
        ("Temperature", "Temperature", "°C"), ("Pressure", "Pressure (hPa)", "hPa"),
        ("Cloud cover (total)", "Cloud_cover (%)", "%"), ("Wind speed", "Wind_speed_10m (km/h)", "km/h"),
        ("Direct radiation", "direct_radiation (W/m²)", "W/m²"),
        ("Diffuse radiation", "diffuse_radiation (W/m²)", "W/m²"),
        ("Shortwave radiation", "Shortwave_radiation (W/m²)", "W/m²")]
for name, col, unit in spec:
    s = raw[col]
    fmt = (lambda v: f"{v:.3f}") if unit in ("kWh", "€/kWh") else (lambda v: f"{v:.1f}")
    dd_rows.append([name, unit, f"{fmt(s.min())} – {fmt(s.max())}", fmt(s.mean()), f"{int(s.isna().sum()):,}"])
P("The training file has one row per hour and 18 columns: the time stamp, household demand, solar production "
  "(the complete column pv and three copies pv_mod1–pv_mod3 with gaps), the electricity price and eleven "
  "weather variables. {T:dictionary} lists the most important ones (the three other cloud-cover columns behave "
  "like the total). Demand and PV are energy per hour, in kWh; a 5 kW limit therefore means at most 5 kWh in "
  "one hour. One hour, 2013-12-31 23:00, is missing from the file.")
T("dictionary", dd_rows, "Data dictionary of the training file (one value per hour).", [4.2, 1.6, 4.0, 2.2, 2.6])
P("**Which clock?** The file labels every time stamp as UTC. Comparing the PV and radiation data with sunrise "
  "and sunset in Tallinn showed that the household data is in fact on Estonian winter time (UTC+2) all year, "
  "and that the weather data from 1 January 2014 onwards is one hour late. I moved that weather data one hour "
  "earlier. Afterwards, the number of hours with PV output but no sunlight dropped from about 90 to 25 per "
  "module. All times in this report are Estonian winter time.")
P("**Expectations before plotting.** I expected PV to peak around midday and demand to peak in the evening at "
  "about 17:00. I then plotted three December days ({F:days}). PV did peak around midday. Demand did not "
  "follow my expectation: on 3 December the morning demand was higher than I expected, and on the other days "
  "the evening peak started around 18:00 rather than 17:00. The plot showed me that the peak time changes from "
  "day to day.")
F("days", FIG / "pv_demand_price_2013-12-03_05.png", 15.5,
  "PV production, demand and electricity price on 3–5 December 2013.")
P("**Digitalisation.** Digital meters and online services now tell households how much electricity they use "
  "in each hour and what it costs, so they can shift their use to cheaper hours. One thing in this dataset "
  "that an Estonian household would not have had twenty years ago is exactly that: hourly consumption "
  "combined with hourly market prices. The Estonian electricity market was fully opened to all consumers only "
  "in 2013.")
P("**Why solar generation data matters.** It shows when and how much solar energy is produced and how well "
  "that matches the household's demand. A household can use it to shift consumption into sunny hours, use "
  "more of its own solar power and pay less. Businesses use the same data to plan their energy use and to "
  "decide when to use, store or sell the electricity they produce.")

# --- 3 Demand behaviour -------------------------------------------------------------------
H("3 How household demand behaves (Task 2)")
P("To understand demand, I split it into three parts with a classical additive decomposition: a slowly changing "
  "level (the trend), a pattern that repeats every day (the seasonality) and what is left over (the "
  "residual). Demand = trend + seasonality + residual. The steps were:")
B("Trend: for every hour, the average demand over the 24 hours around it. This removes the daily up-and-down.")
B("Daily pattern: subtract the trend, then average the result for each hour of the day over all 364 days. "
  "The 24 averages are shifted so that they add up to zero.")
B("Seasonality: this daily pattern repeated every day. Residual: demand minus trend minus seasonality.")
P("{F:decomp} shows the result. The **trend** is the household's daily level of use: higher in winter (monthly "
  "average 0.61 kWh per hour in February) than in summer (0.41 kWh in July), and it drops to the base load of "
  "about 0.25 kWh when the household is away, for example on 19–26 July, at Christmas and on 23–28 January. "
  "The **seasonality** is one fixed day: low at night, a morning peak at 08:00 and the main peak in the "
  "evening at 18:00–20:00. The **residual** contains the short spikes of 2–4 kWh and everything that makes a "
  "day different from the average day.")
F("decomp", FIG / "demand_classical_decomposition.png", 13.0,
  "Classical additive decomposition of hourly demand: demand, trend, seasonality and residual, "
  "July 2013 – June 2014.")
P("**Prediction before looking at the result:** the seasonal effect would be strongest in winter, because "
  "electricity demand is highest during this season.")
P("**What the decomposition shows** ({F:season}): the daily swing between night and evening is largest in March "
  "(0.72 kWh), November (0.67), February (0.65) and December (0.64), and smallest in July (0.30). So my "
  "prediction was mostly right, with one difference: January, the coldest month, has a smaller swing (0.53) "
  "than September. The reason is that I mixed up the level of demand with the size of the daily swing. Cold "
  "weather raises the level, but the swing comes from dark evenings combined with a normal routine at home. "
  "In January the household was away for several days (12–13 and 23–28 January), and on those days there was "
  "no daily pattern at all.")
F("season", FIG / "demand_classical_seasonal_index_by_month.png", 15.5,
  "Left: the daily pattern found by the decomposition. Right: the size of the daily swing in each month.")
P("**Typical demand profiles.** I grouped all hours by hour of the day and calculated the average (and the "
  "median and spread) for each hour; I did the same separately for weekdays and weekends, and for the four "
  "seasons ({F:profiles}). An average day goes from 0.28 kWh at 04:00 to 0.74 kWh at 19:00. Weekdays and "
  "weekends are almost the same on average (0.530 and 0.531 kWh), and winter days are higher than summer days "
  "at almost every hour.")
F("profiles", FIG / "demand_profiles.png", 15.5,
  "Typical demand profiles: average day, weekday vs weekend, and by season.")
P("**Which part varies most?** The residual carries 68 % of the variation in demand, the daily pattern 17 % "
  "and the trend 14 %. In simple words: two thirds of the hour-to-hour changes are neither the daily rhythm "
  "nor the general level, but short spikes and day-specific behaviour that cannot be seen in advance. This "
  "series will therefore be hard to forecast, and even good models will have sizeable errors.")

# --- 4 Plan -------------------------------------------------------------------------------
H("4 Project plan (Task 3)")
P("{F:plan} shows my project plan, based on the data science lifecycle: from understanding the household's "
  "goal, through collecting and cleaning the data, exploring it and building features, to modelling, "
  "evaluation and the final battery plan.")
F("plan", ASSETS / "project_plan_flowchart.png", 15.5, "Project plan following the data science lifecycle.")
P("**Where I expected the most effort.** In data cleaning, feature engineering and above all modelling. "
  "Task 2 showed that the series is noisy: 68 % of its variation is residual, so the trend and the daily "
  "pattern are not obvious. Task 1 showed gaps in all three PV copies (437–510 hours each). Modelling depends "
  "strongly on choosing the right features and comparing several models fairly, so I expected the largest "
  "challenge there.")
P("**External data.** No external data was required: the files already contain demand, PV, prices and "
  "weather. A holiday calendar and information about when the household is away would help explain the "
  "absence periods. The location of the site (Tallinn) turned out to be useful as well, to check which clock "
  "the time stamps use.")

# --- 5 Visualisation ------------------------------------------------------------------------
H("5 Showing the data (Task 4)")
summ = [["", "Mean", "Median", "Std. dev.", "Min", "Max", "Hours at zero"]]
for name, col, unit in (("Demand (kWh)", "Demand", ""), ("PV (kWh)", "pv", ""), ("Price (€/kWh)", "Price", "")):
    s = raw[col]
    summ.append([name, f"{s.mean():.3f}", f"{s.median():.3f}", f"{s.std():.3f}", f"{s.min():.3f}",
                 f"{s.max():.3f}", f"{(s == 0).mean():.0%}"])
P("{F:series} shows demand, PV and price over the whole year, and {T:summary} summarises them. Demand is "
  "low most of the time (median 0.38 kWh) with occasional high spikes, so its mean is higher than its median. "
  "PV is zero in 53 % of the hours (night) and produces much more in summer. The price is fairly stable "
  "around 0.045 €/kWh, with some expensive hours.")
F("series", FIG / "timeseries_demand_pv_price.png", 15.5,
  "Hourly demand, PV production and electricity price, July 2013 – June 2014.")
T("summary", summ, "Summary statistics of demand, PV and price (hourly values).")
P("I also used two other kinds of plots: monthly bars ({F:monthly}) and histograms ({F:honest}). The monthly "
  "plot is the most informative for this project, because it shows clearly when PV produces more than the "
  "household uses (March–September) and when it falls short (October–February). Every plot answers one "
  "question but hides another ({T:answers}).")
F("monthly", FIG / "monthly_pv_vs_demand.png", 15.5,
  "Monthly PV production and demand; the number above each month is PV minus demand in kWh.")
T("answers", [
    ["Plot", "Question it answers", "Question it hides"],
    ["Year of hourly data", "How do demand, PV and price change through the year?",
     "What happens within a day: the daily cycles merge into a band."],
    ["Monthly bars", "In which months does PV cover demand?",
     "Day-to-day changes and the hours of the day; a summer surplus cannot be stored for winter."],
    ["Histograms", "How often does each value occur?", "When the values occur, and how demand and PV match in time."],
], "What each plot answers and what it hides.", [3.2, 5.8, 6.5])
P("**A misleading figure.** {F:misleading} shows the histograms with a separate vertical scale for each panel; "
  "{F:honest} shows them on a shared scale. With separate scales the PV histogram looks as full as the demand "
  "histogram, so a reader would wrongly conclude that PV produces electricity in as many hours as the household "
  "uses it, when in fact PV is zero in more than half of all hours.")
F("misleading", FIG / "histograms_misleading.png", 15.0,
  "Misleading version: each panel has its own vertical scale.")
F("honest", FIG / "histograms_honest.png", 15.0, "Honest version: demand and PV on a shared scale.")

# --- 6 Cleaning -----------------------------------------------------------------------------
H("6 Cleaning the PV data (Task 5)")
P("**Problems found.** The three PV columns pv_mod1–pv_mod3 are copies of the complete pv column: wherever they "
  "have a value, it is exactly the same. Each copy has gaps (437, 491 and 510 hours). There are no negative or "
  "impossible values; the 10 highest values in pv_mod2 (up to 4.49 kWh) are real sunny-day peaks, not errors. "
  "Other inconsistencies were the hours with PV output but no sunlight (explained by the clock difference in "
  "Section 2), 6 hours with strong sunlight but zero PV (perhaps a shutdown) and the missing hour on 31 December.")
P("**Why the values are missing.** Statisticians name three cases: values missing completely at random (MCAR), "
  "missing because of another measured variable (MAR), or missing because of the value itself (MNAR). The data "
  "shows a different case for each column ({T:mechanisms}).")
T("mechanisms", [
    ["Column", "Case", "Evidence in the data"],
    ["pv_mod1", "Completely at random (MCAR)", "About 5 % missing in every month and at every hour, short gaps (at most 3 h), and the true PV behind the gaps (0.653 kWh) is the same as elsewhere (0.660 kWh)."],
    ["pv_mod2", "Depends on the value itself (MNAR)", "Never missing at night; the higher the true output, the more often it is missing: 2 % at 0–1 kWh, 78 % at 4–5 kWh."],
    ["pv_mod3", "Depends on temperature (MAR)", "Missing in all 510 hours above 20 °C and in none of the 8,249 hours at or below 20 °C (temperature as delivered)."],
], "Why the values are missing in each PV column.", [2.0, 3.8, 9.7])
P("**Filling the gaps in pv_mod1.** I compared five methods ({T:imputation}). Every method uses only pv_mod1 "
  "itself; the complete pv column is used only to check the result. Deletion simply drops the missing hours. "
  "Mean imputation fills every gap with the average. Linear interpolation draws a straight line between the "
  "hours on both sides of the gap. KNN and MICE are multivariate methods: they look at several values of "
  "pv_mod1 at once (the previous and next hour and the same hour on the day before and after) and learn from "
  "similar hours.")
T("imputation", [
    ["Method", "Type", "Average error (kWh)", "Explained share (R²)", "Change in variance", "Annual total (kWh)"],
    ["Deletion", "deletion", "–", "–", "+0.5 %", "5,496"],
    ["Mean imputation", "univariate", "0.817", "0.00", "−4.5 %", "5,784"],
    ["Linear interpolation", "univariate", "0.191", "0.86", "−0.7 %", "5,771"],
    ["KNN (5 neighbours)", "multivariate", "0.193", "0.84", "−0.5 %", "5,763"],
    ["MICE (Extra Trees)", "multivariate", "0.168", "0.88", "−0.4 %", "5,772"],
    ["True values (pv)", "", "", "", "", "5,781"],
], "The five methods for pv_mod1, scored on the 437 missing hours.", [3.6, 2.2, 2.2, 2.4, 2.4, 2.7])
P("MICE is the best method: the smallest error and the closest variance and annual total. Linear interpolation "
  "is a close second and much simpler, because the gaps are short and PV changes smoothly from hour to hour. "
  "Deletion keeps the average right but loses 285 kWh (5 %) of the yearly total, and mean imputation is useless "
  "(R² = 0) because it ignores day and night. {F:gaps} shows interpolation at a few typical gaps: almost "
  "perfect at night, weaker on cloudy days when the output jumps from hour to hour.")
F("gaps", FIG / "pv_mod1_interpolation_before_after.png", 10.5,
  "Representative gaps in pv_mod1: as recorded (left, grey band = missing hour) and after linear "
  "interpolation (right, dot = filled value, cross = true value).")
P("**Physically impossible values.** Mean imputation puts 0.66 kWh into night hours, for example at "
  "2013-07-05 02:00, when the sun is down; it does this in all 198 night gaps. Interpolation gives 0.515 kWh at "
  "2013-11-13 07:00, before sunrise, because it draws a line from 0 at 06:00 to 1.03 kWh at 08:00. KNN puts no PV "
  "into night hours and MICE only five tiny values (at most 0.10 kWh).")
P("**Using the methods live.** A live system must clean each value when it arrives, without knowing the "
  "future. All four filling methods use future information ({T:live}), so only deletion could run live as "
  "built. Instead I would use a small model that predicts pv_mod1 from its own past values (1, 2, 24 and 48 "
  "hours earlier), together with a night rule: if pv_mod1 was 0 at this hour on all of the last 14 days, the gap "
  "is set to 0. Its average error is 0.213 kWh, against 0.301 kWh for simply repeating the last value.")
T("live", [
    ["Method", "Uses information from after the gap?", "Usable live?"],
    ["Deletion", "No", "Yes, but leaves a hole"],
    ["Mean imputation", "Yes: the average of the whole year", "No"],
    ["Linear interpolation", "Yes: the next observed value", "No"],
    ["KNN and MICE", "Yes: the next hour, the next day and the whole year", "No"],
], "Which methods could clean data as it arrives.", [3.6, 8.0, 3.9])

# --- 7 Features ----------------------------------------------------------------------------------
H("7 Inputs for the forecast (Task 6)")
P("**Description.** Demand is skewed: most hours are low (median 0.38 kWh) and a few are very high (up to "
  "4.40 kWh). The climate is cold (average 7.5 °C, from −18.3 to 28.9 °C) and mostly cloudy (median cloud cover "
  "88 %). {F:heatmap} shows that demand depends mainly on the hour of the day and the season, and "
  "{F:temperature} that it rises as it gets colder, but only moderately: on the coldest days (below −5 °C) demand "
  "is even lower, because some of those days fall into absence periods.")
F("heatmap", FIG / "demand_heatmap_month_hour.png", 14.0, "Average demand by month and hour of the day.")
F("temperature", FIG / "demand_by_temperature_band.png", 13.0, "Average demand by outdoor temperature.")
P("**Distributions.** No variable follows a normal (bell-shaped) distribution. With almost 9,000 values the "
  "formal tests reject normality for everything, so I judged by the shape of the histograms. Hourly demand has "
  "a long tail of high values; radiation is zero at night and cloud cover is mostly 0 % or 100 %. I applied a "
  "logarithm to demand (skewness from 2.49 to 0.85), a square root to wind speed (0.50 to −0.11) and a square "
  "root plus a day/night flag to radiation. Temperature and pressure are already close to normal.")
P("**Features.** I built three inputs: a lag feature (demand at the same hour yesterday), a calendar feature "
  "(hour of the day) and a weather feature (heating degree-hours, i.e. how far the average temperature of the "
  "last 24 hours is below 15 °C). I chose a 24-hour lag because the forecast for tomorrow is made at midnight, "
  "so any lag shorter than 24 hours is not yet known; among the allowed lags, 24 hours is most strongly related "
  "to demand (correlation 0.52, against 0.33 for one week).")
P("Each input must be known when the forecast is made, at 00:00 for all 24 hours of the next day ({T:features}). "
  "Heating degree-hours for the same hour need that day's temperature, which is not known at midnight (0 h lead "
  "time), so I removed it and used yesterday's value instead. Keeping it would have taught the model to rely on "
  "information it never has in real use, and the test scores would have looked better than reality.")
T("features", [
    ["Input", "Built from", "Known at", "Lead time", "Used?"],
    ["Demand 24 h ago", "Demand at the same hour yesterday", "end of that hour yesterday", "23 h", "Yes"],
    ["Hour of day", "The time stamp", "always", "unlimited", "Yes"],
    ["Heating degree-hours", "Temperature up to the target hour", "after the target hour", "0 h", "No, removed"],
    ["Heating degree-hours, 24 h ago", "Temperature up to the same hour yesterday", "end of that hour yesterday", "23 h", "Yes"],
], "When each input becomes known.", [3.8, 4.6, 3.6, 1.8, 1.7])
rank = pd.read_csv(ROOT / "outputs" / "tables" / "266083_feature_ranking.csv", index_col=0)
names = {"hour": "Hour of day", "demand_lag_24h": "Demand 24 h ago",
         "heating_degree_hours_lag_24h": "Heating degree-hours, 24 h ago"}
rank_rows = [["Rank", "Input", "Correlation", "Mutual information", "Importance in a model (kWh)"]]
for f, r in rank.sort_values("final_rank").iterrows():
    rank_rows.append([str(int(r["final_rank"])), names[f], f"{r['spearman_abs_rho']:.2f}",
                      f"{r['mutual_information']:.3f}", f"{r['permutation_mae_increase']:.3f}"])
P("**Ranking.** I ranked the inputs with three simple methods and averaged the ranks ({T:ranking}). Hour of day "
  "is first: daily routines (sleep, breakfast, dinner) drive household demand, and shuffling the hour raises a "
  "model's error almost seven times more than shuffling yesterday's demand. Yesterday's demand is second: it "
  "tells the model the household's current level of use, for example whether it is at home or away. Together "
  "they give the battery planner the shape and the height of tomorrow's demand curve.")
T("ranking", rank_rows, "Ranking of the three inputs.", [1.3, 4.6, 2.3, 3.0, 4.3])
P("Heating degree-hours rank last. They change slowly from day to day while demand changes from hour to hour; "
  "on cold days yesterday's demand is already high, so the information overlaps; they are zero on 24 % of the "
  "hours; and the household probably does not heat mainly with electricity.")

# --- 8 Protocol -----------------------------------------------------------------------------------
H("8 A fair test and simple baselines (Task 7)")
P("Before building any model, I fixed how every model will be tested, and kept it unchanged for the rest of the "
  "project. The data is split by time, never at random ({T:split}): the model learns from the past and is tested "
  "on later months. Training covers the whole winter; validation is used to compare models and choose settings; "
  "the test month is used only once, for the final score. In addition, the last week of the file (24–30 June) "
  "is tested day by day: every day the model learns from all earlier data and forecasts the next 24 hours at "
  "midnight, exactly as a real system would.")
T("split", [
    ["Set", "Period", "Months", "Share", "Used for"],
    ["Training", "1 Jul 2013 – 31 Mar 2014", "9", "75 %", "learning"],
    ["Validation", "1 Apr – 31 May 2014", "2", "17 %", "comparing models, choosing settings"],
    ["Test", "1 – 30 Jun 2014", "1", "8 %", "one final score"],
    ["Walk-forward", "24 – 30 Jun 2014", "7 days", "", "day-by-day check"],
], "How the training file is split.", [2.6, 4.6, 1.6, 1.5, 5.2])
P("A random split would be wrong here: neighbouring hours are strongly related (correlation 0.71), so a model "
  "tested on random hours would already have seen the hours just before and after, and would look almost "
  "perfect without really forecasting anything.")
P("**Error measures.** MAE is the average error in kWh. nRMSE is the typical error relative to an average hour; "
  "it punishes large misses more. I divide by the average demand of the training period, 0.5374 kWh, and use "
  "this one number everywhere so that all scores are comparable.")
P("**Baselines.** Simple rules show what any real model must beat ({T:baselines}): repeat the last known hour "
  "(naïve), copy the same hour yesterday or a week ago (seasonal naïve), or use yesterday's average for every "
  "hour (moving average).")
T("baselines", [
    ["Baseline", "Validation MAE", "Validation nRMSE", "Test MAE", "Test nRMSE", "Walk-forward MAE", "Walk-forward nRMSE"],
    ["Naïve (last hour)", "0.301", "0.907", "0.220", "0.702", "0.261", "0.829"],
    ["Same hour yesterday", "0.277", "0.899", "0.220", "0.733", "0.258", "0.847"],
    ["Same hour last week", "0.293", "0.904", "0.247", "0.775", "0.240", "0.824"],
    ["Yesterday's average", "0.266", "0.721", "0.227", "0.629", "0.275", "0.743"],
], "Errors of the four baselines (MAE in kWh).", [3.6, 1.9, 2.0, 1.6, 1.7, 2.3, 2.4])
P("Before computing the baselines I predicted, from the training data alone, that copying yesterday would reach "
  "nRMSE 0.859. The actual value on validation was 0.899, so my prediction was 4.5 % too low (on the calmer test "
  "month it was 17 % too high). **The bar for any model is therefore validation MAE 0.266 kWh and nRMSE 0.721**, "
  "the best baseline on each measure.")

# --- 9 Statistical models ------------------------------------------------------------------------
H("9 Statistical models (Task 8)")
P("Statistical time-series models (ARIMA) need a series whose average level does not drift. Two standard tests "
  "disagreed on the raw series (ADF −9.83 says stable, KPSS 2.74 says not), because the level shifts with the "
  "season and with absences. After taking the difference between each hour and the hour before, both tests "
  "agreed that the series is stable (ADF −33.4, KPSS 0.03). Differencing by 24 hours made the series noisier "
  "(variance +48 %), so I used only the hour-to-hour difference.")
P("The autocorrelation plots of the differenced series ({F:acf}) tell which model order to use. The ACF has two "
  "clear spikes (lags 1 and 2) and then drops to almost zero, while the PACF fades out slowly; this pattern points "
  "to a moving-average model of order 2, ARIMA(0,1,2). Small spikes every 24 hours add a daily term, giving "
  "SARIMA(0,1,2)(1,0,0)24. As a second model, an automatic search picked ARIMA(3,1,1).")
F("acf", FIG / "acf_pacf_differenced.png", 15.5, "Autocorrelation (ACF) and partial autocorrelation (PACF) of "
  "the hour-to-hour differences of demand; the grey band marks correlations too small to matter "
  "(±1.96/√n).")
T("arima", [
    ["Model", "In-sample, 1 h ahead (nRMSE)", "In-sample, day ahead (nRMSE)", "Validation MAE / nRMSE", "Walk-forward MAE / nRMSE"],
    ["SARIMA(0,1,2)(1,0,0)24", "0.602", "0.688", "0.255 / 0.692", "0.256 / 0.697"],
    ["ARIMA(3,1,1)", "0.593", "0.700", "0.267 / 0.693", "0.238 / 0.684"],
    ["Best baseline", "–", "–", "0.266 / 0.721", "0.240 / 0.743"],
], "The two statistical models against the best baseline.", [3.8, 2.8, 2.8, 3.1, 3.1])
P("{T:arima} compares the two models. The gap between the in-sample fit and the walk-forward result comes almost "
  "entirely from the forecast horizon, not from overfitting: one hour ahead the model knows the previous hour, "
  "but a day-ahead forecast does not, so its forecast flattens towards the average (nRMSE 0.602 → 0.688). On new "
  "data it barely gets worse (0.688 → 0.697). I chose SARIMA: it is the only model that beats the bar on both "
  "measures on validation, and its daily term gives the forecast a daily shape. Both models beat the baselines "
  "mainly on nRMSE, because their flat forecasts avoid big misses but still miss the peaks.")
P("**Adding the strongest input.** Adding hour of day to SARIMA (a SARIMAX model) lets the forecast follow the "
  "daily shape. The error drops in every set: validation MAE from 0.255 to 0.229 kWh (−10 %), test from 0.216 to "
  "0.190 (−12 %) and walk-forward from 0.256 to 0.205 (−20 %); nRMSE improves by 6–8 %.")

# --- 10 ML ----------------------------------------------------------------------------------------
H("10 Machine learning (Task 9)")
P("For the machine-learning model I used gradient-boosted decision trees. They work well with a few thousand "
  "rows and a handful of inputs, and they find combinations of inputs (for example hour of day together with the "
  "recent level) by themselves. The model forecasts each hour from the previous hours' demand (1, 2, 24 and "
  "168 hours earlier and the average of the last 24 hours), the hour of the day, the day of the week and "
  "yesterday's temperature. It is tested exactly like the other models.")
T("ml", [
    ["Model", "Validation MAE", "Validation nRMSE", "Test MAE", "Test nRMSE"],
    ["Gradient boosting", "0.186", "0.648", "0.155", "0.557"],
    ["Multi-output ridge (Section 11)", "0.221", "0.647", "0.187", "0.548"],
    ["SARIMAX + hour", "0.229", "0.652", "0.190", "0.566"],
    ["Best baseline", "0.266", "0.721", "0.220", "0.629"],
], "The machine-learning model against the other models (MAE in kWh).", [5.4, 2.4, 2.6, 2.4, 2.6])
P("Gradient boosting has the lowest average error of all models ({T:ml}) and clearly beats the bar. On nRMSE it "
  "only ties with the simpler ridge model: it forecasts the typical hour and does not try to catch the spikes, "
  "which nRMSE weighs most.")
P("**Settings.** I compared eight combinations of settings on the validation months only ({T:hyper}). The most "
  "important choice was the error the model learns to reduce: the absolute error instead of the squared error "
  "lowered the validation MAE from 0.233 to 0.186 kWh, because squared error lets the rare spikes pull every "
  "forecast up.")
T("hyper", [
    ["Setting", "Tried", "Chosen", "Why"],
    ["Error to minimise", "squared, absolute", "absolute", "Spikes cannot be timed a day ahead; aiming at the typical value gives MAE 0.186 instead of 0.233."],
    ["Tree depth", "3, 6", "6", "Deeper trees can combine more inputs; slightly better (0.186 vs 0.189)."],
    ["Number of trees", "200, 500", "200", "500 trees were not better (0.187), so the smaller model was kept."],
    ["Learning rate", "fixed", "0.05", "A common, careful value."],
    ["Minimum hours per leaf", "fixed", "40", "A single spike cannot form its own rule."],
], "Chosen settings of the gradient-boosting model.", [3.5, 2.8, 1.8, 7.4])
P("**Which input carries the improvement?** I added the inputs one at a time, always the one that helps most "
  "({T:forward}). Yesterday's demand at the same hour brings two thirds of the total improvement, hour of day "
  "and the average of the last 24 hours most of the rest: together 96 %. Temperature adds a little; the other "
  "inputs add nothing or make the model slightly worse. This agrees with my ranking in Task 6: hour of day and "
  "yesterday's demand are the two important inputs, and heating degree-hours are last. The new input that "
  "matters is the 24-hour average, which tracks the household's recent level, for example during absences.")
T("forward", [
    ["Step", "Input added", "Validation MAE (kWh)", "Improvement (kWh)"],
    ["0", "none (always forecast the median)", "0.241", "–"],
    ["1", "demand 24 h ago", "0.205", "0.036"],
    ["2", "hour of day", "0.195", "0.009"],
    ["3", "average of the last 24 h", "0.188", "0.007"],
    ["4–9", "the other six inputs together", "0.186", "0.002"],
], "Improvement contributed by each input, added one at a time.", [1.4, 6.4, 3.6, 3.6])
P("**Inputs that made the model worse.** Three examples, kept in the model and reported: the 24-hour average "
  "and temperature lower the average error but raise the large errors on the test month (nRMSE +0.013 and "
  "+0.009), because they pull the forecast towards a smooth typical value and miss the peaks. Demand one and two "
  "hours earlier hardly help: inside the forecast day these values are the model's own guesses, so errors are "
  "fed back. The day of the week adds a little noise, because there are only about 39 training weeks.")
P("**A configuration that failed.** I expected the squared-error model with deep trees and 500 trees to have "
  "the best nRMSE. It had the worst (0.686 against 0.648). The reason is overfitting: on the training data its "
  "error was very small (nRMSE 0.34) but on new data large (0.57), because it had learned the particular "
  "situations before past spikes. In the day-ahead forecast it then predicted peaks at the wrong times: 95 hours "
  "above 0.9 kWh, of which only 14 were real, and each false peak was fed into the next hour.")

# --- 11 Forecast week -----------------------------------------------------------------------------
H("11 Forecasting a new week (Task 10)")
P("The forecasting pipeline repeats the whole process on the unseen forecast week (1–7 July 2014): it loads and "
  "cleans the files, then every night at 00:00 refits the models on all data so far and forecasts the next "
  "24 hours. Three models run in their best configuration: SARIMAX + hour from Task 8, gradient boosting from "
  "Task 9 and, for comparison, a multi-output ridge model that predicts all 24 hours of tomorrow at once from "
  "today's 24 hourly values. The best model was chosen on validation before the week was scored: gradient "
  "boosting (validation MAE 0.186 against 0.221 for the ridge).")
P("**Strategy.** SARIMAX and gradient boosting are recursive: they forecast one hour, use that forecast as "
  "input for the next hour, and so on. In theory the errors can therefore grow with the horizon. The ridge model "
  "is multi-output: it never feeds its own forecasts back.")
T("week", [
    ["Forecast", "Week MAE (kWh)", "Week nRMSE"],
    ["Gradient boosting", "0.142", "0.520 (best)"],
    ["Multi-output ridge", "0.200", "0.541"],
    ["SARIMAX + hour", "0.200", "0.557"],
    ["Naïve (last hour)", "0.132 (best)", "0.560"],
    ["Yesterday's average", "0.160", "0.550"],
    ["Same hour yesterday", "0.186", "0.716"],
], "Results on the forecast week, 1–7 July 2014.", [6.0, 4.2, 4.2])
P("Gradient boosting has the best nRMSE of all forecasts ({T:week}, {F:week}). On average error the flat naïve "
  "baseline wins this week (0.132 against 0.142), because 4–6 July were quiet days when the household was away "
  "and a flat line happened to be right.")
F("week", FIG / "forecast_week_rolling.png", 15.5,
  "Day-by-day forecasts of the three models and the best baseline, 1–7 July 2014.")
P("**Error per hour ahead.** {F:steps} shows the error for each of the 24 forecast hours. The error does not "
  "grow with the horizon; it follows the time of day: small at night, largest around 08:00, when the morning "
  "routine varies most from day to day, and small again late in the evening. For gradient boosting the error at "
  "23:00 (0.044 kWh) is as small as at 00:00 (0.045), because its own forecasts enter only through the inputs "
  "one and two hours back, which matter little. SARIMAX does drift at night.")
F("steps", FIG / "forecast_week_error_by_step.png", 15.5,
  "Average error for each forecast hour (top) and how much demand varies between days at that hour (bottom).")
T("days", [
    ["Day", "Gradient boosting MAE", "Same hour yesterday MAE", "Better?"],
    ["Tue 1 Jul", "0.164", "0.320", "Yes"], ["Wed 2 Jul", "0.195", "0.317", "Yes"],
    ["Thu 3 Jul", "0.134", "0.206", "Yes"], ["Fri 4 Jul", "0.057", "0.033", "No"],
    ["Sat 5 Jul", "0.048", "0.030", "No"], ["Sun 6 Jul", "0.053", "0.034", "No"],
    ["Mon 7 Jul", "0.346", "0.366", "Yes"],
], "Best model against copying yesterday, day by day (MAE in kWh; the result is the same with nRMSE).",
  [3.0, 4.2, 4.6, 3.0])
P("Day by day, the best model beat \"copy yesterday\" on four of seven days ({T:days}). It lost on 4–6 July, "
  "when demand stayed flat at about 0.33 kWh and the household appears to have been away: copying yesterday was "
  "then almost exact. The model came close (0.05 kWh), because it followed the low level of the previous days.")
P("**Uncertainty.** {F:interval} shows an 80 % prediction interval for the ridge model on 1 July: the range that "
  "should contain the real demand in 8 of 10 hours, built from the model's errors on the validation months. The "
  "interval does not widen steadily with the horizon. It is narrow at night (0.09 kWh at 03:00), when demand is "
  "steady, and wide in the daytime (1.30 kWh at 14:00), when past errors were largest. Over the week, 82.7 % of "
  "the hours fell inside the interval.")
F("interval", FIG / "forecast_day_prediction_interval.png", 15.5,
  "Forecast for 1 July 2014 with its 80 % prediction interval (top) and the interval width per hour (bottom).")

# --- 12 Battery -----------------------------------------------------------------------------------
H("12 From forecast to decision: planning the battery (Task 11)")
P("Finally, the forecast is used for what it was built for. For 8 July 2014 the optimiser finds the cheapest "
  "battery schedule for the 24 hours: the cost of electricity bought from the grid minus the income from "
  "electricity sold. Price and PV (a low and a high PV profile) are given; demand comes from the gradient-boosting "
  "forecast. The system has PV up to 5 kW, a 10 kWh battery with 5 kW charging and discharging, and a 5 kW grid "
  "connection. The assumptions are fixed for every run ({T:assumptions}).")
T("assumptions", [
    ["Assumption", "Value", "Reason"],
    ["Battery charge range", "0.5–9.5 kWh", "Very deep or very full charge wears the battery."],
    ["Start and end of the day", "start 5 kWh, end at least 5 kWh", "Without an end condition the optimiser empties the battery and the bill looks 31.5 cents lower: energy that was already stored would be used as if it were free, and tomorrow would start empty."],
    ["Battery losses", "90 % round trip", "Typical for a home battery; a lossless battery would overstate the benefit."],
    ["Charging and discharging at once", "not allowed", "Enforced with an on/off variable for every hour (the same for buying and selling)."],
    ["Selling price", "80 % of the buying price", "The retailer keeps a margin, so using own energy is worth more than selling it."],
], "Fixed assumptions of the battery optimisation.", [4.0, 3.8, 7.7])
P("**The plan** ({F:schedule}) buys cheap grid electricity early in the morning (5.0 c/kWh at 06:00) and fills "
  "the battery, sells part of it at the price peak around 10:00–11:00 (10.2 c/kWh) and uses the rest in the "
  "evening. At 23:00 it refills the battery to 5 kWh for the next day.")
F("schedule", FIG / "storage_schedule_8jul.png", 15.5,
  "Optimal battery plan for 8 July 2014: price, demand and PV, grid exchange, battery power and state of "
  "charge; low PV (left) and high PV (right). In the bottom panels the dotted lines are the battery limits "
  "(0.5 and 9.5 kWh) and the dashed line the start and minimum end level (5 kWh).")
P("**Low PV against high PV.** On the low-PV day the sun never covers the household's demand, so all stored "
  "energy comes from the grid: the battery simply moves cheap night and morning electricity into expensive "
  "hours. On the high-PV day the battery is already full when the morning sun peaks, so the surplus is sold; "
  "after the price peak it refills from the afternoon sun instead of the grid, and that solar energy is used in "
  "the evening. The battery saves about 23 cents on the low-PV day and 20 cents on the high-PV day. If selling "
  "paid the full price, the battery would trade much more (more than two full cycles a day); if selling paid "
  "nothing, it would only store solar energy for the evening.")
T("cost", [
    ["8 July 2014 (EUR)", "Low PV", "High PV"],
    ["Plan with the forecast: expected cost", "0.488", "−0.340"],
    ["Plan with the real demand (perfect forecast)", "0.633", "−0.201"],
    ["Plan with the forecast: actually paid", "0.658", "−0.172"],
    ["Cost of the forecast error", "0.025", "0.029"],
], "What the forecast error costs the household (negative cost = income).", [7.5, 3.5, 3.5])
P("**What the forecast error costs.** I ran the optimisation twice: once with the forecast and once with the "
  "real demand ({T:cost}). The forecast-based plan, carried out against the real demand, costs 2.5 cents more on "
  "the low-PV day and 2.9 cents more on the high-PV day: about 11–15 % of what the battery saves. Comparing only "
  "the two plans would be misleading: the forecast plan expects to pay 14 cents less, but only because the "
  "forecast underestimated the day's demand (9.8 against 11.6 kWh).")
P("**A better forecast by RMSE is not always a better decision.** Over 1–8 July, in 18 of 54 comparisons the "
  "model with the smaller RMSE led to the more expensive battery plan. On 8 July (high PV), gradient boosting "
  "has an RMSE of 0.222 kWh and costs 2.9 cents extra, while copying yesterday has an RMSE three times larger "
  "(0.603) but costs only 1.7 cents extra ({F:decision}). The important decision is at 11:00: how much stored "
  "energy to sell and how much to keep for the evening. Gradient boosting expected a quiet evening and sold too "
  "much; most of the large errors of \"copy yesterday\" fall in midday hours that the sun covers anyway, so they "
  "cost almost nothing. RMSE treats every hour equally, but money depends on a few hours and on whether the "
  "household is buying or selling. A model should therefore be chosen by the cost of its decisions, not by "
  "RMSE alone.")
F("decision", FIG / "storage_rmse_vs_decision_8jul.png", 15.0,
  "8 July, high PV: two forecasts with different RMSE and the battery charge their plans follow.")

# --- 13 Conclusion ----------------------------------------------------------------------------------
H("13 Conclusion")
P("The problem was to forecast tomorrow's household demand well enough for a battery plan that lowers the "
  "electricity bill. It was solved in four steps:")
B("The data was understood and repaired: the time stamps were put on the right clock, and the gaps in the PV "
  "data were explained and filled (MICE, average error 0.168 kWh).")
B("A fair test was fixed first: models must beat simple rules (MAE 0.266 kWh, nRMSE 0.721) on months they "
  "have not seen.")
B("The best forecast came from gradient boosting with yesterday's demand, the hour of the day and the recent "
  "level: on the unseen week its nRMSE was 0.520, the best of all forecasts. Demand is hard to forecast, "
  "because two thirds of its variation are spikes and day-specific behaviour.")
B("With this forecast the battery plan saves 20–23 cents on 8 July; the forecast error costs 2.5–2.9 cents of "
  "that. A lower RMSE did not always give a better decision.")
P("Next steps would be to choose models by the money their decisions cost rather than by RMSE, to add "
  "information about when the household is away, and to re-plan the battery during the day instead of only "
  "once at midnight.")

# --- Appendix -----------------------------------------------------------------------------------------
H("Appendix: AI use log")
P("I used an AI assistant (Claude Code) for coding, analysis and drafting. I checked its answers against my data "
  "and notebooks ({T:ailog}).")
T("ailog", [
    ["What I asked for", "What I did with the answer", "Why (if edited or rejected)"],
    ["A suitable ML model for Task 9", "Accepted gradient boosting; rejected TiRex", "TiRex uses only past demand, but Task 9 requires exogenous inputs."],
    ["Where the ML improvement comes from", "Rejected the first answer", "It credited demand one hour earlier; adding inputs one at a time on my data showed that this input adds almost nothing to a day-ahead forecast."],
    ["Filling the gaps in pv_mod1", "Corrected", "Its version used weather data and a night rule built from the true pv column. I required pv_mod1 only; MICE then became the best method."],
    ["Checking the time stamps", "Edited", "It could not determine the site; I gave the location (Tallinn). The data then showed the household on UTC+2 and the 2014 weather one hour late."],
    ["Text for the decomposition", "Corrected", "It attributed nRMSE 0.72 to copying yesterday; my baseline table showed it belongs to yesterday's average (copying yesterday: 0.90)."],
    ["Adapting my battery optimisation code", "Accepted, edited", "It found that the charge equation divided by the battery size (the battery behaved like 100 kWh); I kept my selling price and charge limits."],
    ["Shortening and restructuring this report", "[to complete: accepted / edited]", "[to complete]"],
    ["Routine: plotting, notebooks, git, formatting", "Accepted", "–"],
], "AI use log.", [4.6, 4.0, 6.9])


# ==================================================================================
# RENDERING
# ==================================================================================

def number_blocks():
    fig, tab, refs = {}, {}, {}
    for b in BLOCKS:
        if b[0] == "F":
            fig[b[1]] = len(fig) + 1
        elif b[0] == "T":
            tab[b[1]] = len(tab) + 1
    return fig, tab


FIGN, TABN = number_blocks()
USED = set()


def resolve(text):
    def sub(m):
        kind, key = m.group(1), m.group(2)
        USED.add((kind, key))
        return f"Figure {FIGN[key]}" if kind == "F" else f"Table {TABN[key]}"
    return re.sub(r"\{([FT]):([a-z]+)\}", sub, text)


doc = docx.Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Cm(2.54))
TEXT_W = 21.0 - 2 * 2.54

for st in doc.styles:
    if st.type in (1, 2, 3):
        st.font.name = FONT
        st.font.size = Pt(12)
        st.font.color.rgb = RGBColor(0, 0, 0)
        rpr = st.element.get_or_add_rPr()
        rpr.get_or_add_rFonts().set(qn("w:eastAsia"), FONT)
        if st.type == 1:
            pf = st.paragraph_format
            pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
            pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
            pf.line_spacing = 1.08
            pf.space_before, pf.space_after = Pt(0), Pt(8)
            if st.name.startswith("Heading") or st.name == "Title":
                st.font.bold = True
                st.font.italic = False
                pf.space_before, pf.space_after = Pt(12), Pt(6)
                pf.keep_with_next = True


def add_text(p, text, bold_all=False):
    for i, part in enumerate(re.split(r"\*\*", text)):
        if part:
            r = p.add_run(part)
            r.bold = bold_all or (i % 2 == 1)
            r.font.name = FONT
            r.font.size = Pt(12)


# title page
for text, bold in (("Home Energy Management System", True),
                   ("Forecasting household electricity demand and planning a home battery", True),
                   ("ITS8080 Energy Data Science, semester project", False), ("", False),
                   ("Eve Plakk", True), ("266083", False), ("Tallinn, December 2026", False), ("", False),
                   (f"Code and notebooks: {REPO}", False), (f"Notebook viewer: {NBVIEWER}", False)):
    p = doc.add_paragraph()
    if text:
        add_text(p, text, bold_all=bold)
doc.paragraphs[-1].add_run().add_break(WD_BREAK.PAGE)

for b in BLOCKS:
    kind = b[0]
    if kind == "H":
        doc.add_paragraph(b[1], style="Heading 2")
    elif kind == "P":
        add_text(doc.add_paragraph(), resolve(b[1]))
    elif kind == "B":
        add_text(doc.add_paragraph(style="List Bullet"), resolve(b[1]))
    elif kind == "F":
        _, key, path, width, caption = b
        p = doc.add_paragraph()
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_after = Pt(2)
        p.add_run().add_picture(str(path), width=Cm(min(width, TEXT_W)))
        c = doc.add_paragraph()
        add_text(c, f"**Figure {FIGN[key]}.** {caption}")
    elif kind == "T":
        _, key, rows, caption, widths = b
        c = doc.add_paragraph()
        c.paragraph_format.keep_with_next = True
        c.paragraph_format.space_after = Pt(2)
        add_text(c, f"**Table {TABN[key]}.** {caption}")
        t = doc.add_table(rows=len(rows), cols=len(rows[0]))
        t.style = "Table Grid"
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                cell = t.cell(i, j)
                cp = cell.paragraphs[0]
                cp.paragraph_format.space_after = Pt(0)
                add_text(cp, str(val), bold_all=(i == 0))
                if widths:
                    cell.width = Cm(widths[j])
        doc.add_paragraph().paragraph_format.space_after = Pt(0)

missing = [("F", k) for k in FIGN if ("F", k) not in USED] + [("T", k) for k in TABN if ("T", k) not in USED]
assert not missing, f"never referred to in the text: {missing}"
doc.save(OUT)


# --- rough page estimate (A4, 12 pt, 1.08 spacing) ---------------------------------------------
LINE_CM = 12 * 1.08 * 0.03528 * 1.15          # line height incl. leading
CHARS_PER_LINE = 88
height = 0.0
for b in BLOCKS:
    if b[0] in ("P", "B"):
        n = len(re.sub(r"\{[FT]:[a-z]+\}", "Figure 10", b[1]).replace("**", ""))
        height += (-(-n // CHARS_PER_LINE)) * LINE_CM + 0.28
    elif b[0] == "H":
        height += LINE_CM + 0.63
    elif b[0] == "F":
        w, h = Image.open(b[2]).size
        height += min(b[3], TEXT_W) * h / w + 2 * LINE_CM + 0.3
    elif b[0] == "T":
        rows, widths = b[2], b[4] or [TEXT_W / len(b[2][0])] * len(b[2][0])
        for row in rows:
            lines = max(-(-len(str(v)) // max(1, int(w * 5.2))) for v, w in zip(row, widths))
            height += lines * LINE_CM + 0.1
        height += 2 * LINE_CM + 0.3
pages = 1 + height / (29.7 - 2 * 2.54)
words = sum(len(re.sub(r"\{[FT]:[a-z]+\}", "Figure", b[1]).split()) for b in BLOCKS if b[0] in ("P", "B"))
print(f"saved {OUT.name}: {len(FIGN)} figures, {len(TABN)} tables, {words:,} words of text, "
      f"estimated {pages:.0f} pages (title page included)")
