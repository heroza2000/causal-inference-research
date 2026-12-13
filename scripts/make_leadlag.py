#!/usr/bin/env python
"""Lead-lag network before and after removing the market factor.

Runs Granger tests over every ordered pair in the universe, twice: once on
raw returns and once on returns with the leading principal component
projected out. Both pass through Benjamini-Hochberg FDR control.

    python scripts/make_leadlag.py
    python scripts/make_leadlag.py --lags 5 --fdr 0.01

Writes figures/fig4_leadlag.{svg,png,pdf} and the underlying matrices to
data/processed/.

Granger causality is predictive precedence, not structural causation. A
surviving link says one series' past improves a forecast of another's; it
does not say one moves the other.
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
from matplotlib.patches import Patch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from causal.leadlag import granger_matrix  # noqa: E402
from causal.universe import SECTORS  # noqa: E402

SANS = ["system-ui", "DejaVu Sans", "Segoe UI", "Helvetica", "Arial"]

# Two themes. "site" samples the live ozaghoinnovations.com palette: the
# surface and the gold accent are taken from the page itself, and that pair
# clears the lightness band, chroma floor and 3:1 contrast against its own
# background, so the figure drops onto the dark page without restyling.
THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666",
                  axis="#c2c2c2", link="#257de0", empty="#f2f2f2"),
    # Figures on ozaghoinnovations.com sit on white cards inside the dark
    # page, so "site" is white. The brand gold #c8933a measures 2.73:1 on
    # white, below the 3:1 floor; #b07d1f is the nearest step that clears it.
    "site": dict(surface="#ffffff", ink="#1c1a16", ink2="#6b6356",
                 axis="#cfc9bd", link="#b07d1f", empty="#f3f1ec"),
    # The page background itself, for a figure placed directly on it.
    # Matches the printed whitepaper: navy marks, gold rules, white page.
    "paper": dict(surface="#ffffff", ink="#0a1f3d", ink2="#44546b",
                  axis="#c9a227", link="#0a1f3d", empty="#eef0f3"),
    "site_dark": dict(surface="#111827", ink="#f0ebe0", ink2="#9a9080",
                      axis="#39404f", link="#c8933a", empty="#1a2234"),
}
T = THEMES["light"]

SECTOR_LABEL = {
    "mega_tech": "Mega tech", "financials": "Financials", "semis": "Semis",
    "software": "Software", "healthcare": "Health", "industrials": "Industrials",
    "consumer": "Consumer", "other": "Other",
}


def sector_order(tickers):
    """Order names by sector so the matrix has visible blocks."""
    lookup = {t: s for s, group in SECTORS.items() for t in group}
    rows, bounds, labels = [], [], []
    for sector in SECTOR_LABEL:
        members = [t for t in tickers if lookup.get(t) == sector]
        if not members:
            continue
        labels.append((SECTOR_LABEL[sector], len(rows) + len(members) / 2))
        rows.extend(sorted(members))
        bounds.append(len(rows))
    rows.extend(t for t in tickers if t not in rows)   # anything unmapped
    return rows, bounds[:-1], labels


def panel(ax, mat, order, bounds, labels, title, subtitle):
    m = mat.loc[order, order].to_numpy().astype(float)
    ax.imshow(np.ma.masked_where(m == 0, m), cmap=matplotlib.colors.ListedColormap([T["link"]]),
              interpolation="nearest", aspect="equal", zorder=2)
    ax.imshow(np.ones_like(m), cmap=matplotlib.colors.ListedColormap([T["empty"]]),
              interpolation="nearest", aspect="equal", zorder=1)

    for b in bounds:
        ax.axhline(b - 0.5, color=T["axis"], linewidth=0.8, zorder=3)
        ax.axvline(b - 0.5, color=T["axis"], linewidth=0.8, zorder=3)

    pos = [p for _, p in labels]
    names = [n for n, _ in labels]
    ax.set_xticks(pos); ax.set_xticklabels(names, fontsize=8, color=T["ink2"], rotation=45, ha="right")
    ax.set_yticks(pos); ax.set_yticklabels(names, fontsize=8, color=T["ink2"])
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_color(T["axis"])

    ax.set_title(title, fontsize=11.5, fontweight="bold", loc="left", pad=16, color=T["ink"])
    ax.text(0, 1.015, subtitle, transform=ax.transAxes, fontsize=9.5, color=T["ink2"], va="bottom")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--closes", default="data/processed/close_wide.csv")
    p.add_argument("--out-dir", default="figures")
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--lags", type=int, default=3)
    p.add_argument("--fdr", type=float, default=0.05)
    p.add_argument("--bare", action="store_true",
                   help="Omit the in-figure title and footnote, for a paper "
                        "where the caption carries them.")
    p.add_argument("--theme", choices=sorted(THEMES), default="light",
                   help="'site' uses the ozaghoinnovations.com palette.")
    args = p.parse_args(argv)

    global T
    T = THEMES[args.theme]

    path = Path(args.closes)
    if not path.exists():
        raise SystemExit(f"{path} not found. Run scripts/export_features.py first.")

    px = pd.read_csv(path, index_col=0, parse_dates=True)
    ret = np.log(px).diff().iloc[1:]

    # Complete-case over all names would be capped by the shortest series, so
    # drop the short-history names instead and keep the decade.
    counts = ret.notna().sum()
    keep = counts[counts == counts.max()].index
    dropped = sorted(set(ret.columns) - set(keep))
    ret = ret[keep].dropna()
    print(f"{len(keep)} names with full history; dropped {len(dropped)}: {', '.join(dropped)}")
    print(f"window {ret.index.min().date()} to {ret.index.max().date()}, {len(ret)} days")

    raw = granger_matrix(ret, lags=args.lags, n_factors=0, fdr_q=args.fdr)
    clean = granger_matrix(ret, lags=args.lags, n_factors=1, fdr_q=args.fdr)
    for tag, r in (("raw", raw), ("factor removed", clean)):
        print(f"{tag:16s} {r.n_significant:5d} / {r.n_tests} pairs "
              f"({100 * r.density:.1f}%)")

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    clean.significant.to_csv(data_dir / "leadlag_significant.csv")
    clean.fstats.to_csv(data_dir / "leadlag_fstats.csv")
    clean.top_links(25).to_csv(data_dir / "leadlag_top_links.csv", index=False)

    order, bounds, labels = sector_order(list(ret.columns))
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": SANS,
                         "figure.facecolor": T["surface"], "axes.facecolor": T["surface"],
                         "savefig.facecolor": T["surface"], "savefig.bbox": "tight"})

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.2))
    panel(axes[0], raw.significant, order, bounds, labels, "Raw returns",
          f"{raw.n_significant:,} of {raw.n_tests:,} pairs ({100*raw.density:.0f}%)")
    panel(axes[1], clean.significant, order, bounds, labels,
          "Market factor removed",
          f"{clean.n_significant} of {clean.n_tests:,} pairs ({100*clean.density:.1f}%)")

    if not args.bare:
        fig.suptitle("Lead-lag links surviving multiple-testing correction, "
                     f"{len(ret.columns)} US equities",
                     fontsize=13.5, fontweight="bold", x=0.5, y=1.06, color=T["ink"])
        fig.text(0.5, 1.005,
                 f"Granger tests at {args.lags} lags on daily returns, "
                 f"{ret.index.min().year}–{ret.index.max().year}; "
                 f"Benjamini-Hochberg FDR q={args.fdr}. Row leads column.",
                 ha="center", fontsize=10, color=T["ink2"])
    fig.legend(handles=[Patch(facecolor=T["link"], label="Link survives FDR control")],
               loc="lower center", frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.07),
               labelcolor=T["ink2"])
    if not args.bare:
        fig.text(0.5, -0.115,
                 "Granger causality is predictive precedence, not structural causation. "
                 "Removing one common factor eliminates "
                 f"{100*(1 - clean.n_significant/max(raw.n_significant,1)):.0f}% "
                 "of the apparent network.",
                 ha="center", fontsize=9, color=T["ink2"])

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.theme == "light" else f"_{args.theme}"
    if args.bare:
        suffix += "_bare"
    stem = out_dir / f"fig4_leadlag{suffix}"
    for ext in ("svg", "png", "pdf"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)
    print(f"\n{stem}.svg / .png / .pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
