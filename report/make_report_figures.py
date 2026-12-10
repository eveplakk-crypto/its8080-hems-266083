"""Redraw the report's figures so that every label prints at 12 pt.

The analysis figures in outputs/figures are drawn 11-15 in wide for the
notebooks, but the report places them about 6 in wide, which shrinks their
text to 5-6 pt. This script reruns the plotting steps of main.py and, just
before each report figure is saved, resizes it to its printed width (the
width it gets in build_final_report.py) and sets all of its text to 12 pt.
The results go to outputs/report_figures; outputs/figures is not touched.

    python report/make_report_figures.py
"""

import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.ticker import FixedFormatter, Locator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "report_figures"

#: Printed width in cm for every figure used in the report (must match
#: build_final_report.py) and, optionally, the printed height in cm.
PRINT_CM = {
    "pv_demand_price_2013-12-03_05.png": (15.5, 10.5),
    "demand_classical_decomposition.png": (15.5, 17.0),
    "demand_classical_seasonal_index_by_month.png": (15.5, 8.0),
    "demand_profiles.png": (15.5, 10.0),
    "timeseries_demand_pv_price.png": (15.5, 14.0),
    "monthly_pv_vs_demand.png": (15.5, 9.5),
    "pv_mod1_interpolation_before_after.png": (15.5, 22.0),
    "demand_heatmap_month_hour.png": (15.5, 11.5),
    "demand_by_temperature_band.png": (15.5, 8.0),
    "acf_pacf_differenced.png": (15.5, 14.0),
    "forecast_week_rolling.png": (15.5, 12.0),
    "forecast_week_error_by_step.png": (15.5, 17.0),
    "forecast_day_prediction_interval.png": (15.5, 12.0),
    "storage_schedule_8jul.png": (15.5, 21.0),
    "storage_rmse_vs_decision_8jul.png": (15.5, 12.0),
    "histograms_misleading.png": (15.5, 9.0),
    "histograms_honest.png": (15.5, 9.0),
}
FONT_PT = 12
FONT_FAMILY = "Times New Roman"   # same as the report body text


def _profiles(fig):
    """Drop the end-of-line labels (the legends name the lines) and put each
    panel's legend under its own panel."""
    for ax in fig.axes:
        for text in list(ax.texts):
            text.remove()
        ax.set_xlim(0, 23)
        if ax.get_legend() is not None:
            ax.legend(*ax.get_legend_handles_labels(), loc="upper center",
                      bbox_to_anchor=(0.5, -0.32), fontsize=FONT_PT, frameon=False)


def _monthly(fig):
    """Stand the PV - demand numbers on end so neighbours do not collide, and
    move the legend under the plot."""
    ax = fig.axes[0]
    for text in ax.texts:
        text.set_rotation(90)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ax.legend(*ax.get_legend_handles_labels(), loc="upper center",
              bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=FONT_PT, frameon=False)


def _interpolation(fig):
    """Six gaps x (before, after): keep only the case name as the row title
    (the dots and crosses show interpolated and true values) and gather the
    legends under the figure."""
    handles = {}
    for i, ax in enumerate(fig.axes):
        for h, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, h)
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        title = " ".join(ax.get_title("left").split())
        if i % 2 == 0:
            ax.set_title(title.removesuffix(" — before"), loc="left", fontsize=FONT_PT)
        else:
            ax.set_title("after interpolation" if i == 1 else "", loc="left", fontsize=FONT_PT)
    for ax in fig.axes:
        if ax.get_xlabel():
            ax.set_xlabel("time (EET, UTC+2)")
    fig.legend(list(handles.values()),
               [t.replace("pv_mod1", "pv_mod1") for t in handles] , loc="outside lower center",
               ncol=2, fontsize=FONT_PT, frameon=False)


def _temperature(fig):
    """Put the day counts and the band names on two lines so they fit."""
    ax = fig.axes[0]
    for text in ax.texts:
        if text.get_text().endswith(" days"):
            text.set_text(text.get_text().replace(" days", "\ndays"))
    ax.set_xticks(ax.get_xticks(), [t.get_text().replace(" to ", "\nto ")
                                    for t in ax.get_xticklabels()], fontsize=FONT_PT)


def _acf(fig):
    """Move the explanatory notes so that they stay inside their panels."""
    for ax in fig.axes:
        for note in ax.texts:
            text = note.get_text()
            if text.startswith("decays slowly"):
                note.set_text("decays slowly\nover ~24 lags")
                note.xyann = (25, -45)
            elif text.startswith("small spikes"):
                note.xyann = (25, -110)
    _fit_legends(fig, fig.canvas.get_renderer(), PRINT_CM["acf_pacf_differenced.png"][0])


#: Figure-specific adjustments, applied instead of the generic legend fix.
TWEAKS = {"demand_profiles.png": _profiles, "monthly_pv_vs_demand.png": _monthly,
          "pv_mod1_interpolation_before_after.png": _interpolation,
          "demand_by_temperature_band.png": _temperature,
          "acf_pacf_differenced.png": _acf}
CM = 1 / 2.54

_original_savefig = Figure.savefig
saved = {}


def _overlaps(boxes, pad):
    return any(a.x1 + pad > b.x0 and b.x1 + pad > a.x0 and
               a.y1 + pad > b.y0 and b.y1 + pad > a.y0
               for a, b in zip(boxes, boxes[1:]))


def _thin_tick_labels(fig, renderer):
    """Show fewer ticks where tick labels collide."""
    for _ in range(4):
        changed = False
        fig.canvas.draw()
        for ax in fig.axes:
            for axis in (ax.xaxis, ax.yaxis):
                labels = [t for t in axis.get_ticklabels() if t.get_visible() and t.get_text()]
                if len(labels) < 3:
                    continue
                boxes = sorted((t.get_window_extent(renderer) for t in labels),
                               key=lambda b: (b.x0, b.y0))
                if not _overlaps(boxes, pad=1.0 * FONT_PT * fig.dpi / 72):
                    continue
                changed = True
                if isinstance(axis.get_major_formatter(), FixedFormatter):
                    for i, t in enumerate(axis.get_ticklabels()):   # fixed ticks: hide labels
                        t.set_visible(t.get_visible() and i % 2 == 0)
                else:
                    axis.set_major_locator(_EveryNth(axis.get_major_locator(), 2))
        if not changed:
            return


def _wrap_ylabels(fig, renderer):
    """Re-wrap y-axis labels that are taller than their panel."""
    for ax in fig.axes:
        label = ax.yaxis.label
        text = " ".join(label.get_text().split())
        if not text:
            continue
        panel = ax.get_window_extent(renderer).height
        if label.get_window_extent(renderer).height <= panel:
            continue
        label.set_text(text)
        full = label.get_window_extent(renderer).height
        chars = max(6, int(len(text) * panel / full * 0.95))
        label.set_text(textwrap.fill(text, chars, break_long_words=False))


def _fit_legends(fig, renderer, width_cm):
    """Legends that do not fit inside their panel (wider than it, or covering
    a large part of it) are merged into one legend below the figure, with
    long labels wrapped to the printed width."""
    moved = {}
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is None:
            continue
        panel = ax.get_window_extent(renderer)
        box = legend.get_window_extent(renderer)
        if box.width <= panel.width and box.width * box.height <= 0.3 * panel.width * panel.height:
            continue
        for handle, label in zip(*ax.get_legend_handles_labels()):
            moved.setdefault(label, handle)
        legend.remove()
    if not moved:
        return
    labels = list(moved)
    ncol = 1 if max(map(len, labels)) > 30 else min(3, len(labels))
    chars = int(width_cm / ncol / (0.55 * FONT_PT * 0.0353)) - 6
    fig.legend(list(moved.values()), [textwrap.fill(t, chars) for t in labels],
               loc="outside lower center", ncol=ncol, fontsize=FONT_PT, frameon=False)


def _wrap_xlabels(fig, renderer):
    """Re-wrap x-axis labels that are wider than their panel."""
    for ax in fig.axes:
        label = ax.xaxis.label
        text = " ".join(label.get_text().split())
        if not text:
            continue
        panel = ax.get_window_extent(renderer).width
        label.set_text(text)
        full = label.get_window_extent(renderer).width
        if full > panel:
            label.set_text(textwrap.fill(text, max(10, int(len(text) * panel / full * 0.95))))


class _EveryNth(Locator):
    """Keep every n-th tick of another locator."""

    def __init__(self, base, n):
        self.base, self.n = base, n

    def set_axis(self, axis):
        super().set_axis(axis)
        self.base.set_axis(axis)

    def __call__(self):
        return self.base()[::self.n]

    def tick_values(self, vmin, vmax):
        return self.base.tick_values(vmin, vmax)[::self.n]


def _wrap_titles(fig, width_cm):
    """Wrap panel titles so that each fits its share of the printed width."""
    for ax in fig.axes:
        for loc in ("left", "center", "right"):
            title = ax.get_title(loc)
            if not title:
                continue
            text = " ".join(title.split())
            share = ax.get_position().width          # fraction of the figure
            # about 0.55 em per character at 12 pt; 1 pt = 0.0353 cm
            chars = max(12, int(share * width_cm / (0.6 * FONT_PT * 0.0353)))
            ax.set_title(textwrap.fill(text, chars), loc=loc, fontsize=FONT_PT)


def _report_savefig(fig, fname, *args, **kwargs):
    """Save report figures at print size with 12 pt text; skip all others."""
    name = Path(str(fname)).name
    if name not in PRINT_CM:
        return None
    width_cm, height_cm = PRINT_CM[name]
    if fig._suptitle is not None:       # the report caption replaces it
        fig._suptitle.set_text("")
    for text in fig.findobj(Text):
        if text.get_text():
            text.set_fontsize(FONT_PT)
            text.set_fontfamily(FONT_FAMILY)
    fig.set_size_inches(width_cm * CM, height_cm * CM)
    _wrap_titles(fig, width_cm)
    # Constrained layout handles legends and shared labels best, but cannot
    # take over a colorbar made without it (zero-height gridspec rows).
    ratios = [r for ax in fig.axes if ax.get_gridspec() is not None
              for r in (*ax.get_gridspec().get_height_ratios(),
                        *ax.get_gridspec().get_width_ratios())]
    fig.set_layout_engine("tight" if 0 in ratios else "constrained")
    fig.canvas.draw()
    # In-plot notes and arrows must not shrink the panels they sit on.
    for ax in fig.axes:
        for text in ax.texts:
            text.set_in_layout(False)
    if name in TWEAKS:
        TWEAKS[name](fig)
    else:
        _fit_legends(fig, fig.canvas.get_renderer(), width_cm)
    for fix in (_wrap_xlabels, _wrap_ylabels, _thin_tick_labels):
        fig.canvas.draw()
        fix(fig, fig.canvas.get_renderer())
    try:
        fig.canvas.draw()
    except ZeroDivisionError:       # constrained layout gave up: fall back
        fig.set_layout_engine("tight")
        fig.canvas.draw()
        print(f"  WARNING {name}: constrained layout failed, used tight layout")
    for text in fig.findobj(Text):
        text.set_fontfamily(FONT_FAMILY)
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    # The report places the image at its own size (never stretched), so the
    # text prints at exactly FONT_PT unless the figure is wider than its slot.
    printed_pt = FONT_PT * min(1.0, width_cm * CM / box.width)
    kwargs.update(dpi=300, bbox_inches="tight", pad_inches=0.03)
    _original_savefig(fig, OUT / name, *args, **kwargs)
    saved[name] = printed_pt
    return None


def histograms(m, df, misleading: bool):
    """Task 4.4: the honest histograms (main.plot_distributions: demand and
    PV on one y-scale) and the deliberately misleading version (PV on its own
    y-scale with wider bins, so its few sunny hours look as many as demand's)."""
    import numpy as np
    m.setup_notebook()
    fig, axes = plt.subplots(1, len(m.SERIES_PANELS), figsize=(14, 4.6))
    if not misleading:
        axes[1].sharey(axes[0])
    for ax, (col, label, color) in zip(axes, m.SERIES_PANELS):
        values, note = m.distribution_values(df, col)
        width = 0.1 if (misleading and col == "pv") else m.BIN_WIDTHS[col]
        top = m.ENERGY_X_MAX if col in ("Demand", "pv") else values.max()
        ax.hist(values, bins=np.arange(0, top + width, width), color=color,
                edgecolor="white", linewidth=0.5)
        digits = 3 if col == "Price" else 2
        ax.axvline(values.median(), color=m.INK_SECONDARY, linewidth=1.5,
                   label=f"median {values.median():.{digits}f}")
        ax.axvline(values.mean(), color=m.INK_SECONDARY, linewidth=1.5,
                   linestyle="--", label=f"mean {values.mean():.{digits}f}")
        ax.set_xlabel(f"{label}, bin {width}")
        ax.set_title(f"{label.split(' (')[0]}: {note}")
        ax.legend(loc="upper right")
        if col in ("Demand", "pv"):
            ax.set_xlim(0, m.ENERGY_X_MAX)
    axes[0].set_ylabel("hours")
    axes[1].tick_params(labelleft=True)
    fig.savefig(OUT / ("histograms_misleading.png" if misleading else "histograms_honest.png"))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    Figure.savefig = _report_savefig
    plt.rcParams["font.family"] = FONT_FAMILY
    plt.rcParams["mathtext.fontset"] = "stix"     # Times-like maths symbols
    import main as m
    m.set_seeds()
    df = m.load_training()
    steps = [
        lambda: m.plot_pv_demand_price(df),
        lambda: m.classical_decomposition(df),
        lambda: m.demand_profiles(df),
        lambda: m.summarize_demand_pv_price(df),
        lambda: m.plot_monthly_pv_vs_demand(df),
        lambda: m.plot_interpolation_cases(df),
        lambda: m.plot_demand_heatmap(df),
        lambda: m.plot_demand_temperature_bars(df),
        lambda: histograms(m, df, misleading=True),
        lambda: histograms(m, df, misleading=False),
        lambda: m.analyse_acf_pacf(df),
        m.run_forecast_pipeline,
        m.optimise_battery,
        m.rmse_vs_decision,
    ]
    for step in steps:
        step()
        plt.close("all")
    missing = sorted(set(PRINT_CM) - set(saved))
    print(f"Saved {len(saved)} report figures to {OUT}")
    for name, pt in saved.items():
        print(f"  {name}: text prints at {pt:.1f} pt")
    if missing:
        print("Not produced:", ", ".join(missing))
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
