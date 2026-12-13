#!/usr/bin/env python
"""Scatter: the most recent day's move against the prior 20 days.

Answers one question — did the names that fell hardest over the month bounce
hardest on the day? A mean-reversion story would show a clear downward slope.

    python scripts/make_scatter.py

Reads data/processed/features_latest.csv (run scripts/export_features.py
first) and writes figures/fig3_day_vs_month.{svg,png}.

Descriptive only. Nothing here is a causal claim.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

# Validated categorical slots 1 and 2. Slot 2 (orange) sits below 3:1 on a
# white surface, so the rule is that it must carry visible direct labels
# rather than lean on hue alone — which it does below.
SURFACE, INK, INK_2 = "#ffffff", "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
OTHER, SEMIS = "#257de0", "#f47230"
SANS = ["system-ui", "DejaVu Sans", "Segoe UI", "Helvetica", "Arial"]

# The semiconductor and semicap complex, taken from causal.universe.SECTORS
# plus AVGO and NVDA, which that file groups under mega-cap technology.
SEMI_TICKERS = {
    "AVGO", "NVDA", "MU", "AMD", "LRCX", "ASML", "AMAT", "CDNS", "SNPS",
    "KLAC", "ADI", "MRVL", "TSM", "INTC", "ENTG", "ACLS", "AEIS", "AZTA",
    "MKSI", "CAMT", "ONTO", "SNDK", "WDC", "STX", "SIMO", "LITE", "COHR",
}

# Named on the chart: the extremes a reader will want identified.
LABEL = {
    "AVGO", "MU", "ASML", "AMAT", "KLAC", "COHR", "NVDA", "AMD", "SNDK",
    "META", "PANW", "CSCO", "IBM", "NOW", "CRM", "ORCL", "DELL", "CVX", "DOW",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", default="data/processed/features_latest.csv")
    parser.add_argument("--out-dir", default="figures")
    args = parser.parse_args(argv)

    path = Path(args.features)
    if not path.exists():
        raise SystemExit(f"{path} not found. Run scripts/export_features.py first.")
    d = pd.read_csv(path)
    date = str(d["date"].iloc[0])
    is_semi = d["ticker"].isin(SEMI_TICKERS)
    r = d["ret_20"].corr(d["ret_1"])

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": SANS,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "xtick.color": INK_2, "ytick.color": INK_2,
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": GRID, "grid.linewidth": 0.8,
        "savefig.facecolor": SURFACE, "savefig.bbox": "tight",
    })

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    ax.grid(zorder=0)
    ax.set_axisbelow(True)
    ax.axhline(0, color=AXIS, linewidth=1.0, zorder=1)
    ax.axvline(0, color=AXIS, linewidth=1.0, zorder=1)

    for mask, colour, name in (
        (~is_semi, OTHER, "Other sectors"),
        (is_semi, SEMIS, "Semiconductors & semicap"),
    ):
        ax.scatter(
            100 * d.loc[mask, "ret_20"], 100 * d.loc[mask, "ret_1"],
            s=90, color=colour, edgecolor=SURFACE, linewidth=1.6,
            label=name, zorder=3 if name.startswith("Semi") else 2,
        )

    for row in d.itertuples():
        if row.ticker not in LABEL:
            continue
        ax.annotate(
            row.ticker,
            xy=(100 * row.ret_20, 100 * row.ret_1),
            xytext=(0, 11), textcoords="offset points",
            ha="center", fontsize=8.5, color=INK, zorder=4,
        )

    ax.set_title("Friday's move against the prior 20 days, 84 US equities",
                 fontsize=13.5, fontweight="bold", loc="left", pad=30, color=INK)
    ax.text(0, 1.035,
            f"Daily returns to {date}. Correlation between the two axes: r = {r:+.2f}",
            transform=ax.transAxes, fontsize=10.5, color=INK_2, va="bottom")
    ax.set_xlabel("Return over the prior 20 trading days", fontsize=10.5, color=INK_2)
    ax.set_ylabel("Return on the day", fontsize=10.5, color=INK_2)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}%"))

    legend = ax.legend(loc="upper left", frameon=False, fontsize=10.5,
                       handletextpad=0.4, borderpad=0.2)
    for text in legend.get_texts():
        text.set_color(INK_2)

    fig.text(0.005, -0.045,
             "Descriptive statistic of one trading day, not a causal claim and not a forecast. "
             "Mean reversion would appear as a downward slope.",
             fontsize=9, color=INK_2)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / "fig3_day_vs_month"
    for ext in ("svg", "png", "pdf"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)

    print(f"{stem}.svg / .png / .pdf")
    print(f"{int(is_semi.sum())} semis, {int((~is_semi).sum())} other, r = {r:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
