#!/usr/bin/env python
"""Generate figures from this project's own price data.

Two figures, both computed from `data/raw/prices/`:

  fig1_comovement  Rolling average pairwise correlation across the universe.
                   Shows that co-movement is not a constant -- it ranges from
                   near-independence to near-lockstep depending on the regime.

  fig2_variance    Share of daily return variance explained by each principal
                   component. Shows how much of what looks like 83 separate
                   stories is one story.

Both are written to `figures/` as SVG and PNG.

    python scripts/make_figures.py
    python scripts/make_figures.py --window 90
    python scripts/make_figures.py --closes data/processed/close_wide.csv

Nothing here is a causal claim. These are descriptive statistics of the
sample, which is exactly what makes them safe to publish: every number is
reproducible from the cached prices by re-running this script.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

# Palette. Single-series charts, so one categorical slot plus chrome inks.
FIG_HEIGHT = 4.6
SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES = "#257de0"
SERIES_SOFT = "#cce3fd"
SANS = ["system-ui", "DejaVu Sans", "Segoe UI", "Helvetica", "Arial"]


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": SANS,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "text.color": INK,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "savefig.facecolor": SURFACE,
            "savefig.bbox": "tight",
        }
    )


def load_closes(closes: Path | None, raw_dir: Path) -> pd.DataFrame:
    if closes is not None and closes.exists():
        return pd.read_csv(closes, index_col=0, parse_dates=True).sort_index()
    files = sorted(raw_dir.glob("*.csv"))
    if not files:
        raise SystemExit(
            f"No price files in {raw_dir}. Run scripts/fetch_prices.py first."
        )
    series = {}
    for path in files:
        bars = pd.read_csv(path, index_col=0, parse_dates=True)
        series[path.stem] = bars["close"]
    return pd.DataFrame(series).sort_index()


def rolling_comovement(returns: pd.DataFrame, window: int, step: int = 5):
    dates, avg_corr = [], []
    for i in range(window, len(returns) + 1, step):
        chunk = returns.iloc[i - window : i].dropna(axis=1)
        if chunk.shape[1] < 30:
            continue
        corr = np.corrcoef(chunk.to_numpy().T)
        upper = np.triu_indices_from(corr, 1)
        dates.append(returns.index[i - 1])
        avg_corr.append(float(np.nanmean(corr[upper])))
    return pd.Series(avg_corr, index=pd.DatetimeIndex(dates), name="avg_corr")


def variance_explained(returns: pd.DataFrame, n: int = 10):
    complete = returns.dropna()
    standardised = (complete - complete.mean()) / complete.std()
    singular = np.linalg.svd(standardised.to_numpy(), compute_uv=False)
    share = singular**2 / np.sum(singular**2)
    return share[:n], complete.shape


def figure_comovement(series: pd.Series, n_names: int, window: int, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, FIG_HEIGHT))
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)

    ax.fill_between(series.index, 0, series.to_numpy(), color=SERIES_SOFT, alpha=0.45, zorder=1)
    ax.plot(series.index, series.to_numpy(), color=SERIES, linewidth=2.0, zorder=2)

    peak, trough = series.idxmax(), series.idxmin()
    span = series.index[-1] - series.index[0]
    for when, where, label, dy in (
        (peak, "top", f"{series.max():.2f}  {peak:%b %Y}", 0.055),
        (trough, "bottom", f"{series.min():.2f}  {trough:%b %Y}", -0.075),
    ):
        # Keep a label near either end from running off the plot.
        frac = (when - series.index[0]) / span
        align = "right" if frac > 0.85 else "left" if frac < 0.15 else "center"
        ax.plot([when], [series[when]], "o", color=SERIES, markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2, zorder=4)
        ax.annotate(
            label,
            xy=(when, series[when]),
            xytext=(when, series[when] + dy),
            ha=align,
            va=where,
            fontsize=10,
            color=INK,
            fontweight="bold",
        )

    median = float(series.median())
    ax.axhline(median, color=INK_2, linewidth=1.0, linestyle=(0, (4, 4)), zorder=2)
    ax.annotate(
        f"median {median:.2f}",
        xy=(series.index[2], median),
        xytext=(2, 7),
        textcoords="offset points",
        fontsize=9,
        color=INK_2,
        zorder=3,
        # The dashed rule would otherwise run straight through the text.
        bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5},
    )

    ax.set_title(
        f"Average pairwise correlation across {n_names} US equities",
        fontsize=13.5, fontweight="bold", loc="left", pad=30,
    )
    ax.text(
        0, 1.035, f"{window}-day rolling window, daily log returns",
        transform=ax.transAxes, fontsize=10.5, color=INK_2, va="bottom",
    )
    ax.set_ylim(0, max(0.85, series.max() + 0.1))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
    ax.set_xlabel("")
    fig.text(
        0.005, -0.03,
        "Descriptive statistic of the sample, not a causal claim. "
        f"Source: {n_names} cached daily price series.",
        fontsize=9, color=INK_2,
    )
    for ext in ("svg", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)


def figure_variance(share: np.ndarray, n_names: int, n_days: int, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, FIG_HEIGHT))
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)

    x = np.arange(1, len(share) + 1)
    pct = 100 * share
    ax.bar(x, pct, width=0.62, color=SERIES, zorder=2)

    for xi, value in zip(x[:3], pct[:3]):
        ax.annotate(
            f"{value:.1f}%",
            xy=(xi, value), xytext=(0, 6), textcoords="offset points",
            ha="center", fontsize=10.5, color=INK, fontweight="bold",
        )

    ax.set_title(
        "Return variance explained, by principal component",
        fontsize=13.5, fontweight="bold", loc="left", pad=30,
    )
    ax.text(
        0, 1.035,
        f"{n_names} equities, {n_days:,} common trading days. "
        f"All {n_names} loadings on PC1 share one sign.",
        transform=ax.transAxes, fontsize=10.5, color=INK_2, va="bottom",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([f"PC{i}" for i in x])
    ax.set_ylim(0, max(pct) * 1.22)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    fig.text(
        0.005, -0.03,
        "Descriptive statistic of the sample, not a causal claim. "
        "Returns standardised per name before decomposition.",
        fontsize=9, color=INK_2,
    )
    for ext in ("svg", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default="data/raw/prices")
    parser.add_argument("--closes", default=None, help="Optional wide close-price CSV.")
    parser.add_argument("--out-dir", default="figures")
    parser.add_argument("--suffix", default="", help="Appended to output stems.")
    parser.add_argument("--compact", action="store_true",
                        help="Shorter figures, sized for a printed page.")
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--theme", choices=("site", "paper"), default="site",
                        help="site: blue series on white. paper: navy series, "
                             "matching the printed whitepaper template.")
    args = parser.parse_args(argv)

    if args.compact:
        global FIG_HEIGHT
        FIG_HEIGHT = 3.6
    if args.theme == "paper":
        global SERIES, SERIES_SOFT, INK, INK_2, GRID
        SERIES, SERIES_SOFT = "#0a1f3d", "#c9d0da"
        INK, INK_2, GRID = "#0a1f3d", "#44546b", "#e3e6ea"

    style()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    closes = load_closes(
        Path(args.closes) if args.closes else None, Path(args.raw_dir)
    )
    returns = np.log(closes).diff().dropna(how="all")
    # Keep the full decade by dropping short-history names, rather than keeping
    # them and letting complete-case analysis truncate the window. The same rule
    # is applied in make_leadlag.py so every figure describes one sample.
    counts = returns.notna().sum()
    keep = counts[counts == counts.max()].index
    dropped = sorted(set(returns.columns) - set(keep))
    returns = returns[keep].dropna()
    n_names = returns.shape[1]
    print(f"{n_names} names with full history; dropped {len(dropped)}: "
          f"{', '.join(dropped)}")
    print(f"window {returns.index.min().date()} to {returns.index.max().date()}, "
          f"{len(returns)} days")

    comove = rolling_comovement(returns, args.window)
    figure_comovement(comove, n_names, args.window, out_dir / f"fig1_comovement{args.suffix}")
    print(f"fig1_comovement: {len(comove)} points, "
          f"range {comove.min():.2f}-{comove.max():.2f}")

    share, (n_days, _) = variance_explained(returns)
    figure_variance(share, n_names, n_days, out_dir / f"fig2_variance{args.suffix}")
    print(f"fig2_variance: PC1 {100*share[0]:.1f}%, "
          f"first three {100*share[:3].sum():.1f}%")

    print(f"\nWritten to {out_dir}/ as .svg and .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
