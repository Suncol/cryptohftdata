"""Command-line interface for daily and batch HFT data downloads."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional, Sequence

import cryptohftdata as chd

from .config import DEFAULT_DATASETS, SUPPORTED_DATASETS
from .downloader import DailyHFTDownloader


def _split_csv_or_list(values: Optional[Sequence[str]]) -> list[str]:
    items: list[str] = []
    for entry in values or ():
        for part in entry.split(","):
            cleaned = part.strip()
            if cleaned:
                items.append(cleaned)
    return items


def _load_symbols_file(path: Path) -> list[str]:
    symbols: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if line:
            symbols.append(line)
    return symbols


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hft-download",
        description=(
            "Download daily high-frequency market datasets (trades, orderbook, "
            "mark_price, open_interest, liquidations) for one or more symbols."
        ),
    )
    parser.add_argument(
        "--exchange",
        default=chd.exchanges.BINANCE_FUTURES,
        help=f"Exchange identifier (default: {chd.exchanges.BINANCE_FUTURES})",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        help="Symbol(s), space- or comma-separated (e.g. BTCUSDT ETHUSDT)",
    )
    parser.add_argument(
        "--symbols-file",
        type=Path,
        help="Optional newline-separated file of symbols for batch runs",
    )
    parser.add_argument(
        "--start-date",
        help="First UTC date inclusive (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--end-date",
        help="Last UTC date inclusive (defaults to --start-date)",
    )
    parser.add_argument(
        "--dates",
        nargs="+",
        help="Explicit UTC date list (alternative to --start-date/--end-date)",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DEFAULT_DATASETS),
        help=(
            "Datasets to download, space- or comma-separated. "
            f"Default: {' '.join(DEFAULT_DATASETS)}. "
            f"Supported: {' '.join(SUPPORTED_DATASETS)}."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Root output directory (default: ./data)",
    )
    parser.add_argument(
        "--mode",
        choices=("bulk", "dataframe"),
        default="bulk",
        help=(
            "Download backend: 'bulk' streams hourly Parquet via R2 S3 (low RAM, "
            "recommended); 'dataframe' uses SDK get_* methods into daily Parquet."
        ),
    )
    parser.add_argument(
        "--layout",
        choices=("hive", "mirror"),
        default="hive",
        help="Directory layout for bulk mode (default: hive)",
    )
    parser.add_argument(
        "--merge-daily",
        action="store_true",
        help="In bulk mode, streaming-merge hourly files into one daily Parquet per dataset",
    )
    parser.add_argument(
        "--remove-hourly",
        action="store_true",
        help="With --merge-daily, delete hourly files after a successful merge",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download and overwrite existing files instead of resuming/skipping",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Concurrent download workers (default: 16)",
    )
    parser.add_argument(
        "--transport",
        choices=("auto", "s3", "api"),
        default="auto",
        help="Transport for bulk mode (default: auto)",
    )
    parser.add_argument(
        "--api-key",
        help="CryptoHFTData API key (defaults to CRYPTOHFTDATA_API_KEY env or .env)",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        help="Optional path to save a JSON summary report of the batch run",
    )
    parser.add_argument(
        "--preview-rows",
        type=int,
        default=0,
        help="Preview the first N rows of each downloaded dataset (default: 0)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose INFO logging",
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
    if args.symbols_file is not None:
        symbols.extend(_load_symbols_file(args.symbols_file))
    if not symbols:
        parser.error("Provide at least one symbol via --symbols or --symbols-file.")

    dates = _split_csv_or_list(args.dates) if args.dates else None
    if dates is None and not args.start_date:
        parser.error("Provide --start-date (with optional --end-date) or --dates.")

    datasets = _split_csv_or_list(args.datasets)

    with DailyHFTDownloader(api_key=args.api_key) as downloader:
        batch_result = downloader.download_batch(
            symbols=symbols,
            start_date=args.start_date,
            end_date=args.end_date,
            dates=dates,
            exchange=args.exchange,
            datasets=datasets,
            output_dir=args.output_dir,
            mode=args.mode,
            layout=args.layout,
            merge_daily=args.merge_daily,
            remove_hourly=args.remove_hourly,
            overwrite=args.overwrite,
            max_workers=args.workers,
            transport=args.transport,
            summary_json=args.summary_json,
        )

    print(batch_result.summary_table())

    if args.preview_rows > 0:
        for day_res in batch_result.results:
            for ds_name, ds_res in day_res.datasets.items():
                if not ds_res.primary_paths:
                    continue
                print(
                    f"\n--- Preview: {day_res.symbol} {day_res.date} {ds_name} "
                    f"(total {ds_res.rows:,} rows) ---"
                )
                print(ds_res.preview(args.preview_rows))

    return 1 if batch_result.has_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
