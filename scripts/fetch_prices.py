#!/usr/bin/env python
"""Fetch daily bars for the universe into data/raw/prices/.

Resumable: anything already cached is skipped, so re-running after a network
drop picks up where it stopped. Nothing is estimated here -- this only puts
validated price files on disk.

    python scripts/fetch_prices.py                  # 10 years, cached names skipped
    python scripts/fetch_prices.py --period 5y      # shorter history
    python scripts/fetch_prices.py --refresh        # re-download everything
    python scripts/fetch_prices.py --tickers AAPL NVDA
    python scripts/fetch_prices.py --include-flagged
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from causal.data import DEFAULT_CACHE, fetch_universe, load_panel  # noqa: E402
from causal.features import build_features  # noqa: E402
from causal.universe import UNIVERSE, single_names  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tickers", nargs="+", help="Specific symbols. Default: the universe.")
    p.add_argument("--period", default="10y", help="History length, e.g. 5y, 10y, max.")
    p.add_argument("--interval", default="1d", help="Bar size. Default 1d.")
    p.add_argument("--cache-dir", default=str(DEFAULT_CACHE), help="Where CSVs are written.")
    p.add_argument("--refresh", action="store_true", help="Re-download even if cached.")
    p.add_argument("--pause", type=float, default=0.4, help="Seconds between requests.")
    p.add_argument("--min-rows", type=int, default=60, help="Reject series shorter than this.")
    p.add_argument(
        "--include-flagged",
        action="store_true",
        help="Include SPY (an index) and Q (unresolved), which are dropped by default.",
    )
    p.add_argument("--skip-feature-check", action="store_true", help="Fetch only.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tickers = args.tickers or (
        list(UNIVERSE) if args.include_flagged else list(single_names())
    )
    cache_dir = Path(args.cache_dir)

    print(f"Fetching {len(tickers)} tickers ({args.period}, {args.interval}) -> {cache_dir}\n")
    report = fetch_universe(
        tickers,
        cache_dir=cache_dir,
        period=args.period,
        interval=args.interval,
        refresh=args.refresh,
        pause=args.pause,
        min_rows=args.min_rows,
    )

    print("\n" + "=" * 70)
    print(report.summary())
    print("=" * 70)

    if args.skip_feature_check:
        return 0 if report.ok else 1

    # Build features once so a schema problem surfaces now, not later.
    panel = load_panel(tickers, cache_dir=cache_dir, min_rows=args.min_rows)
    if not panel:
        print("\nNothing cached, so no features were built.")
        return 1

    rows, thin = {}, []
    for ticker, bars in sorted(panel.items()):
        feats = build_features(bars)
        rows[ticker] = len(feats)
        if len(feats) < 250:
            thin.append((ticker, len(feats)))

    usable = [t for t, n in rows.items() if n > 0]
    print(f"\nFeatures built for {len(usable)}/{len(panel)} tickers")
    if rows:
        print(f"usable rows per ticker: min {min(rows.values())}, max {max(rows.values())}")
    if thin:
        print(f"\n{len(thin)} tickers with under 250 usable rows (short history):")
        for ticker, n in sorted(thin, key=lambda kv: kv[1]):
            print(f"  {ticker}: {n}")
        print("A short series is not an error, but it is thin evidence --")
        print("consider excluding these from cross-sectional comparisons.")

    print("\nNothing has been estimated. Prices and features only.")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
