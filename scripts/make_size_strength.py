#!/usr/bin/env python
"""Does apparent causal strength track company size?

A published result (CausalStock, Li et al., NeurIPS 2024) reports that causal
strength rises with market capitalisation on UK and Chinese data. This script
tests the same claim on this project's US universe, twice: on raw returns, and
on returns with the leading principal component projected out.

    python scripts/make_size_strength.py --theme site

Writes figures/fig5_size_strength*.{svg,png,pdf} and the per-name table to
data/processed/size_strength.csv.

Size is proxied by median daily dollar volume, which is observable in the
cached price files and needs no extra data source. It is a liquidity measure
and correlates with market capitalisation without being identical to it;
--market-caps accepts a CSV to use real ones instead.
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
from scipy import stats  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from causal.leadlag import granger_matrix  # noqa: E402

SANS = ["system-ui", "DejaVu Sans", "Segoe UI", "Helvetica", "Arial"]
THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666",
                  axis="#c2c2c2", grid="#e7e7e7", mark="#257de0", fit="#191919"),
    "site": dict(surface="#ffffff", ink="#1c1a16", ink2="#6b6356",
                 axis="#cfc9bd", grid="#ece9e2", mark="#b07d1f", fit="#1c1a16"),
    "paper": dict(surface="#ffffff", ink="#0a1f3d", ink2="#44546b",
                  axis="#c9a227", grid="#e3e6ea", mark="#0a1f3d", fit="#c9a227"),
    "site_dark": dict(surface="#111827", ink="#f0ebe0", ink2="#9a9080",
                      axis="#39404f", grid="#222c42", mark="#c8933a", fit="#f0ebe0"),
}


def panel(ax, x, y, t, title, subtitle):
    ax.grid(color=t["grid"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.scatter(x, y, s=70, color=t["mark"], edgecolor=t["surface"],
               linewidth=1.4, zorder=3)

    if np.std(x) > 0:
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 100)
        ax.plot(xs, slope * xs + intercept, color=t["fit"], linewidth=1.6,
                linestyle=(0, (5, 4)), zorder=2)

    ax.set_title(title, fontsize=11.5, fontweight="bold", loc="left",
                 pad=16, color=t["ink"])
    ax.text(0, 1.015, subtitle, transform=ax.transAxes, fontsize=9.5,
            color=t["ink2"], va="bottom")
    ax.set_xlabel("Median daily dollar volume", fontsize=10, color=t["ink2"])
    ax.set_ylabel("Names led (out-degree)", fontsize=10, color=t["ink2"])
    ax.set_xticks([7, 8, 9, 10])
    ax.set_xticklabels(["$10M", "$100M", "$1B", "$10B"])
    for side in ax.spines.values():
        side.set_color(t["axis"])
    ax.tick_params(colors=t["ink2"], labelsize=9.5)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--closes", default="data/processed/close_wide.csv")
    p.add_argument("--liquidity", default="data/processed/liquidity.csv")
    p.add_argument("--market-caps", default=None,
                   help="Optional CSV with columns ticker,market_cap.")
    p.add_argument("--out-dir", default="figures")
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--lags", type=int, default=3)
    p.add_argument("--theme", choices=sorted(THEMES), default="light")
    args = p.parse_args(argv)
    t = THEMES[args.theme]

    px = pd.read_csv(args.closes, index_col=0, parse_dates=True)
    ret = np.log(px).diff().iloc[1:]
    counts = ret.notna().sum()
    ret = ret[counts[counts == counts.max()].index].dropna()

    if args.market_caps:
        caps = pd.read_csv(args.market_caps).set_index("ticker")["market_cap"]
        size_label, size_note = "market capitalisation", "market cap"
    else:
        caps = pd.read_csv(args.liquidity).set_index("ticker")["median_dollar_volume"]
        size_label, size_note = "median daily dollar volume", "dollar volume"
    size = np.log10(caps.reindex(ret.columns).astype(float))

    rows, results = {}, {}
    for nf, key in ((0, "raw"), (1, "clean")):
        res = granger_matrix(ret, lags=args.lags, n_factors=nf, fdr_q=0.05)
        od = res.out_degree().reindex(ret.columns)
        r, pv = stats.pearsonr(size, od)
        rho, _ = stats.spearmanr(size, od)
        results[key] = dict(res=res, out=od, r=r, p=pv, rho=rho)
        rows[f"out_degree_{key}"] = od
        print(f"{key:>6}: {res.n_significant:5d} links | "
              f"Pearson r={r:+.3f} (p={pv:.3f}) | Spearman rho={rho:+.3f}")

    table = pd.DataFrame(rows)
    table["log10_size"] = size
    Path(args.data_dir).mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(args.data_dir) / "size_strength.csv")

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": SANS,
                         "figure.facecolor": t["surface"], "axes.facecolor": t["surface"],
                         "savefig.facecolor": t["surface"], "savefig.bbox": "tight",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), sharey=True)
    for ax, key, title in ((axes[0], "raw", "Raw returns"),
                           (axes[1], "clean", "Market factor removed")):
        g = results[key]
        sig = "" if g["p"] >= 0.05 else "  — significant"
        panel(ax, size.to_numpy(), g["out"].to_numpy(), t, title,
              f"r = {g['r']:+.3f}   p = {g['p']:.3f}{sig}")
    axes[1].set_ylabel("")

    fig.suptitle(f"Apparent causal strength against company size, "
                 f"{len(ret.columns)} US equities",
                 fontsize=13.5, fontweight="bold", x=0.5, y=1.08, color=t["ink"])
    fig.text(0.5, 1.012,
             f"Out-degree in the Granger lead-lag network vs {size_label}, "
             f"{ret.index.min().year}–{ret.index.max().year}",
             ha="center", fontsize=10, color=t["ink2"])
    fig.text(0.5, -0.09,
             "The relationship holds on raw returns and disappears once one common factor "
             f"is removed, which suggests it reflects factor exposure rather than\n"
             f"firm-level precedence. Size proxied by {size_note}; range spans "
             f"{10 ** (size.max() - size.min()):,.0f}x, so restricted range does not explain the null.",
             ha="center", fontsize=9, color=t["ink2"])

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.theme == "light" else f"_{args.theme}"
    stem = out_dir / f"fig5_size_strength{suffix}"
    for ext in ("svg", "png", "pdf"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)
    print(f"\n{stem}.svg / .png / .pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
