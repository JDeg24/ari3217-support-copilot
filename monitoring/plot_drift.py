"""Render the tracked weekly CSV without fitting another router."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, FormatStrFormatter
import pandas as pd


def plot(data, destination):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": "#17322f",
                         "axes.labelcolor": "#17322f", "xtick.color": "#304d48", "ytick.color": "#304d48"})
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 5.7), sharex=True)
    fig.subplots_adjust(left=.095, bottom=.12, right=.95, top=.91, hspace=.61)
    series = [
        ("input_psi", "“Refund” query mix (input PSI)", .05, "#09685d",
         (-.012,.18), [0,.05,.10,.15], "Alert 0.05"),
        ("macro-F1", "Router macro-F1", .92, "#28578a",
         (.84,.98), [.86,.92,.98], "Floor 0.920"),
        ("wrong_rate", "Wrong answers as a share of all contacts", .01, "#ac421e",
         (-.0015,.023), [0,.01,.02], "Cap 1%"),
    ]
    for ax, (key, title, limit, colour, bounds, ticks, label) in zip(axes, series):
        ax.set_ylim(*bounds)
        ax.set_xlim(.7,12.35)
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0) if key == "wrong_rate"
                                     else FormatStrFormatter("%.2f"))
        ax.set_title(title, loc="left", fontsize=12, weight="bold", color="#17322f", pad=6)
        ax.axvspan(6.5,12.35,color="#f7efe0", zorder=0)
        ax.axvline(6.5, color="#987542", lw=1.1)
        ax.grid(axis="y", color="#dce5e1", lw=.65)
        ax.axhline(limit, color="#5c645e", ls=(0,(4,4)), lw=1.1)
        ax.text(1,limit,label,va="center",size=10, color="#3a4542",
                bbox={"facecolor":"white","edgecolor":"none","pad":1.3})
        ax.plot(data.week, data[key],color=colour, marker="o",mec="white",mew=1,ms=7,lw=2.3)
        ax.tick_params(length=0,pad=6)
        ax.spines[:].set_visible(False)
    axes[0].text(6.62,.185,"Week 7 policy launch",va="bottom",fontsize=10,color="#83531d")
    axes[-1].set_xticks(range(1,13))
    axes[-1].set_xlabel("Simulated week   (600 contacts per week)",labelpad=7)
    for ext in ("png","pdf"):
        fig.savefig(destination.with_suffix("." + ext), dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    plot(pd.read_csv(args.csv), args.destination)
