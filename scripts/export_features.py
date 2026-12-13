#!/usr/bin/env python
"""Write the feature tables to disk so they can be opened and inspected.

Features are derived data -- regenerable from `data/raw/prices/` at any time --
so they are gitignored and not kept. This script materialises them on demand.

    python scripts/export_features.py                 # both tables
    python scripts/export_features.py --latest-only   # just today's snapshot
    python scripts/export_features.py --tickers NVDA AAPL

Two files are written to `data/processed/`:

  features_latest.csv   one row per ticker, most recent date. Small enough to
                        open in Excel and read across names.
  features_panel.csv    the full history, indexed by date, with a ticker
                        column. Large; use pandas rather than a spreadsheet.

The summary reports the most recent bar date, because a cached dataset goes
stale silently -- every ticker is present and valid, and simply old.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from causal.data import DEFAULT_CACHE, load_panel  # noqa: E402
from causal.features import FEATURE_COLUMNS, build_features  # noqa: E402
from causal.universe import single_names  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tickers", nargs="+", help="Default: the universe.")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--latest-only", action="store_true",
                        help="Skip the large panel file.")
    args = parser.parse_args(argv)

    tickers = args.tickers or list(single_names())
    panel = load_panel(tickers, cache_dir=Path(args.cache_dir))
    if not panel:
        print(f"No cached prices in {args.cache_dir}. Run scripts/fetch_prices.py first.")
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames, latest, empty = [], [], []
    for ticker, bars in sorted(panel.items()):
        feats = build_features(bars)
        if feats.empty:
            empty.append(ticker)
            continue
        frames.append(feats)
        latest.append(feats.iloc[[-1]])

    if not frames:
        print("No ticker produced usable features.")
        return 1

    snapshot = pd.concat(latest).sort_values("ticker").reset_index()
    snap_path = out_dir / "features_latest.csv"
    snapshot.to_csv(snap_path, index=False)
    print(f"{snap_path}  {len(snapshot)} rows x {snapshot.shape[1]} cols")

    if not args.latest_only:
        full = pd.concat(frames)
        panel_path = out_dir / "features_panel.csv"
        full.to_csv(panel_path)
        size_mb = panel_path.stat().st_size / 1e6
        print(f"{panel_path}   {len(full):,} rows x {full.shape[1]} cols  ({size_mb:.0f} MB)")

    # Staleness is the failure mode a cache hides, so say it out loud.
    newest = snapshot["date"].max()
    oldest = snapshot["date"].min()
    today = pd.Timestamp.now().normalize()
    age = (today - pd.Timestamp(newest)).days
    print(f"\nmost recent bar: {pd.Timestamp(newest).date()}  ({age} days ago)")
    if pd.Timestamp(oldest) != pd.Timestamp(newest):
        stale = snapshot.loc[snapshot["date"] < newest, "ticker"].tolist()
        print(f"{len(stale)} ticker(s) not current to that date: {', '.join(stale[:10])}"
              f"{' ...' if len(stale) > 10 else ''}")
    if age > 4:
        print("Cached data is behind. Re-run scripts/fetch_prices.py --refresh to update.")
    if empty:
        print(f"\n{len(empty)} ticker(s) produced no features (too little history): "
              f"{', '.join(empty)}")

    print(f"\n{len(FEATURE_COLUMNS)} features per row. Nothing estimated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
