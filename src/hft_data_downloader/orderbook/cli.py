"""Command-line interface (``hft-build-book``) for full orderbook reconstruction."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional, Sequence

from .builder import OrderbookBuilder
from .config import OrderbookBuildConfig


def _split_csv_or_list(values: Optional[Sequence[str]]) -> list[str]:
    items: list[str] = []
    for entry in values or ():
        for part in entry.split(","):
            cleaned = part.strip()
            if cleaned:
                items.append(cleaned)
    return items


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hft-build-book",
        description=(
            "Reconstruct daily flat-wide Top-N orderbook Parquet snapshots on a fixed "
            "event_time millisecond grid from CryptoHFTData hourly incremental Parquet files."
        ),
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Root directory of raw CryptoHFTData Hive files (read-only).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Target directory for daily Top-N orderbook Parquets, checkpoints, and audit logs.",
    )
    parser.add_argument(
        "--exchange",
        default="binance_futures",
        help="Exchange identifier (default: binance_futures).",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        required=True,
        help="Symbol(s), space- or comma-separated (e.g. BTCUSDT ETHUSDT).",
    )
    parser.add_argument("--start-date", help="Optional inclusive start date (YYYY-MM-DD).")
    parser.add_argument("--end-date", help="Optional inclusive end date (YYYY-MM-DD).")
    parser.add_argument("--dates", nargs="+", help="Explicit UTC date(s) (YYYY-MM-DD).")
    parser.add_argument(
        "--depth",
        type=int,
        default=20,
        help="Number of bid/ask price levels per side (default: 20).",
    )
    parser.add_argument(
        "--freq-ms",
        type=int,
        default=100,
        help="Fixed event_time sampling grid interval in ms (default: 100).",
    )
    parser.add_argument(
        "--soft-gap-ms",
        type=int,
        default=10_000,
        help="Max gap duration (ms) to keep book with crossed-level pruning (default: 10000).",
    )
    parser.add_argument(
        "--soft-recovery-ms",
        type=int,
        default=30_000,
        help="Unbroken duration (ms) after short gap before returning to OK_CONTINUOUS (default: 30000).",
    )
    parser.add_argument(
        "--warmup-ms",
        type=int,
        default=60_000,
        help="Warmup duration (ms) after cold start or hard reset (default: 60000).",
    )
    parser.add_argument(
        "--stale-ms",
        type=int,
        default=5_000,
        help="Inactivity threshold (ms) to mark grid rows STALE_NO_UPDATE (default: 5000).",
    )
    parser.add_argument(
        "--max-book-levels",
        type=int,
        default=2_000,
        help="Max levels retained per side in memory and checkpoints (default: 2000).",
    )
    parser.add_argument(
        "--reanchor-mode",
        choices=("always", "on_gap", "never"),
        default="always",
        help="When to re-anchor on REST snapshots if present (default: always).",
    )
    parser.add_argument(
        "--engine",
        choices=("auto", "cpp", "python"),
        default="auto",
        help="Replay engine implementation (default: auto -> C++17 with Python fallback).",
    )
    parser.add_argument(
        "--compression",
        default="zstd",
        help="Output Parquet compression codec (default: zstd).",
    )
    parser.add_argument(
        "--compression-level",
        type=int,
        default=3,
        help="Zstd compression level (default: 3).",
    )
    parser.add_argument(
        "--row-group-size",
        type=int,
        default=86_400,
        help="Rows per Parquet row group (default: 86400 = 10 groups/day at 100ms).",
    )
    parser.add_argument(
        "--prefetch-workers",
        type=int,
        default=1,
        help="Concurrent hourly Parquet prefetch threads per process (default: 1; use 3-4 on high-mem multi-core VMs).",
    )
    parser.add_argument(
        "--min-free-gib",
        type=float,
        default=10.0,
        help="Pause safely if staging or output disk free space drops below GiB (default: 10.0).",
    )
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=None,
        help="Local temp staging directory before atomic move to output-dir.",
    )
    parser.add_argument(
        "--max-days",
        type=int,
        default=None,
        help="Optional cap on newly built days per symbol in this run.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild even if daily Parquet and checkpoint already exist.",
    )
    parser.add_argument(
        "--allow-trailing-day",
        action="store_true",
        help="Allow building the latest available day even if next day's hour=00 is absent.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only inspect ready/skipped/deferred dates without writing any files.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose INFO logging.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    symbols = _split_csv_or_list(args.symbols)
    if not symbols:
        parser.error("Provide at least one symbol via --symbols.")
    dates = _split_csv_or_list(args.dates) if args.dates else None

    cfg = OrderbookBuildConfig(
        exchange=args.exchange,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        depth=args.depth,
        freq_ms=args.freq_ms,
        soft_gap_ms=args.soft_gap_ms,
        soft_recovery_ms=args.soft_recovery_ms,
        warmup_ms=args.warmup_ms,
        stale_ms=args.stale_ms,
        max_book_levels=args.max_book_levels,
        reanchor_mode=args.reanchor_mode,
        engine=args.engine,
        compression=args.compression,
        compression_level=args.compression_level,
        row_group_size=args.row_group_size,
        prefetch_workers=args.prefetch_workers,
        min_free_gib=args.min_free_gib,
        overwrite=args.overwrite,
        allow_trailing_day=args.allow_trailing_day,
        staging_dir=args.staging_dir,
    )
    builder = OrderbookBuilder(cfg)

    if args.dry_run:
        for sym in symbols:
            plan = builder.plan_symbol_dates(
                sym,
                start_date=args.start_date,
                end_date=args.end_date,
                dates=dates,
            )
            counts: dict[str, int] = {}
            for p in plan:
                counts[p.action] = counts.get(p.action, 0) + 1
            print(f"[{sym}] total={len(plan)} breakdown={counts}")
            for p in plan[:10]:
                print(
                    f"  {p.date}: action={p.action:<18} hrs={p.input_hours:2d} "
                    f"next_h00={p.has_next_day_h00} prev_ckpt={p.has_prev_checkpoint}"
                )
            if len(plan) > 10:
                print(f"  ... ({len(plan) - 10} more dates; last={plan[-1].date} action={plan[-1].action})")
        return 0

    result = builder.build_batch(
        symbols=symbols,
        start_date=args.start_date,
        end_date=args.end_date,
        dates=dates,
        max_days_per_symbol=args.max_days,
    )
    print(result.summary_table())
    return 1 if result.has_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
