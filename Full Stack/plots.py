"""Chart for the app."""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

INK, TEAL, GREY, AMBER, GRID = "#1B2A41", "#0B7A75", "#8D99AE", "#C77D0A", "#E3E7EC"
BASE_STYLE = {"Seasonal naive": (GREY, "--"), "Ridge": ("#6C5B7B", "-."),
              "Naive": ("#B5838D", ":"), "Moving average": ("#5E8B7E", ":")}


def forecast_chart(r, baselines=("Seasonal naive",), show_stock=True):
    fig, ax = plt.subplots(figsize=(9, 3.7))
    fd = r["fut_dates"]
    ax.axvspan(fd[0] - pd.Timedelta(hours=12), fd[-1] + pd.Timedelta(hours=12),
               color="#EEF3F6", zorder=0)
    ax.plot(r["ctx_dates"], r["ctx_sales"], color=INK, alpha=0.45, lw=1.3, label="Past sales (model input)")
    if r["actual"] is not None:
        ax.plot(fd, r["actual"], color=INK, lw=2, marker="o", ms=4, label="Actual sales")
    for name in baselines:
        c, ls = BASE_STYLE[name]
        ax.plot(fd, r["pred"][name], color=c, ls=ls, lw=1.5, label=name)
    ax.plot(fd, r["pred"]["LSTM"], color=TEAL, lw=2.4, marker="o", ms=5, label="LSTM forecast")
    if show_stock:
        ax.step(fd, r["stock"], where="mid", color=AMBER, lw=1.8, label="Suggested stock")
    ax.set_ylabel("units per day")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False, fontsize=8)
    fig.tight_layout()
    return fig
