"""BTCUSDT 单日高频数据下载示例（可直接修改或传参扩展为多标的/多日批量脚本）。

默认行为（直接运行）：
    uv run python examples/download_btcusdt.py

一并下载 BINANCE_FUTURES 上 BTCUSDT 在 2026-11-26 的 5 类数据：
    - trades
    - orderbook
    - mark_price
    - open_interest
    - liquidations

方式一：修改下方「批量配置区」后直接运行，即可批量下载多标的/多日期。
方式二：通过命令行参数覆盖配置，无需改代码，适合 shell / cron 批量调度：
    uv run python examples/download_btcusdt.py \\
        --symbols BTCUSDT ETHUSDT SOLUSDT \\
        --start-date 2026-11-24 --end-date 2026-11-26 \\
        --summary-json data/batch_summary.json
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional, Sequence

import cryptohftdata as chd

from hft_data_downloader import (
    DEFAULT_DATASETS,
    DailyHFTDownloader,
    resolve_api_key,
)

# ============================================================================
# 批量配置区：修改这里即可轻松从单标的/单日切换为多标的/多日批量运行
# ============================================================================
EXCHANGE = chd.exchanges.BINANCE_FUTURES

# 单标的示例；批量下载时直接往列表里追加标的即可，例如 ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
SYMBOLS: list[str] = [
    "BTCUSDT",
    # "ETHUSDT",
    # "SOLUSDT",
]

# 日期区间（闭区间）；下载多日时修改 END_DATE，例如 "2026-11-30"
START_DATE = "2026-11-26"
END_DATE = "2026-11-26"

# 如需下载非连续日期，可将 DATES 改为列表（不为 None 时优先于 START_DATE/END_DATE）：
# DATES: Optional[list[str]] = ["2026-11-20", "2026-11-26"]
DATES: Optional[list[str]] = None

# 需要一并下载的数据集（默认全部 5 类）
DATASETS: tuple[str, ...] = DEFAULT_DATASETS

# 下载落盘根目录
OUTPUT_DIR = Path("data")

# 下载模式：
# - "bulk"（推荐）：通过 R2 S3 直接流式落盘小时级 Parquet，支持断点续传，不会因
#   BTCUSDT orderbook（单日 ~1.5 亿行，pandas 内存峰值 >30 GiB）导致 OOM。
# - "dataframe"：直接调用 SDK 的 get_trades / get_orderbook / get_mark_price /
#   get_open_interest / get_liquidations，仅建议用于小数据量或大内存机器。
MODE = "bulk"

# bulk 模式目录布局："hive"（适合 DuckDB/Polars/PyArrow 分区扫描）或 "mirror"
LAYOUT = "hive"

# 设为 True 可在 bulk 下载完成后，用 PyArrow 低内存流式合并为单日单文件
# （路径：data/daily/<exchange>/<symbol>/<date>/<dataset>.parquet）
MERGE_DAILY = False
REMOVE_HOURLY = False  # 仅在 MERGE_DAILY=True 时生效：合并成功后删除小时分片

OVERWRITE = False  # False 时自动跳过已下载文件（断点续传）
MAX_WORKERS = 16
PREVIEW_ROWS = 3  # 完成后安全预览每个数据集的前 N 行（设为 0 关闭预览）
SUMMARY_JSON: Optional[Path] = OUTPUT_DIR / "last_run_summary.json"

# 默认自动从环境变量 CRYPTOHFTDATA_API_KEY 或项目根目录 .env 读取；
# 也可直接在此填入字符串覆盖。
API_KEY: Optional[str] = None
# ============================================================================


def _split_items(values: Optional[Sequence[str]]) -> list[str]:
    result: list[str] = []
    for entry in values or ():
        for part in entry.split(","):
            cleaned = part.strip()
            if cleaned:
                result.append(cleaned)
    return result


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download BTCUSDT (or a custom batch) daily HFT datasets."
    )
    parser.add_argument("--exchange", default=EXCHANGE)
    parser.add_argument("--symbols", nargs="+", help="覆盖默认 SYMBOLS（支持空格或逗号分隔）")
    parser.add_argument("--symbols-file", type=Path, help="从文本文件读取标的列表（每行一个）")
    parser.add_argument("--start-date", default=START_DATE)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--dates", nargs="+", help="指定离散日期列表（覆盖 start/end）")
    parser.add_argument("--datasets", nargs="+", help="覆盖默认 5 类数据集")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--mode", choices=("bulk", "dataframe"), default=MODE)
    parser.add_argument("--layout", choices=("hive", "mirror"), default=LAYOUT)
    parser.add_argument(
        "--merge-daily",
        action="store_true",
        default=MERGE_DAILY,
        help="流式合并小时文件为单日 Parquet",
    )
    parser.add_argument(
        "--remove-hourly",
        action="store_true",
        default=REMOVE_HOURLY,
        help="合并后删除小时分片",
    )
    parser.add_argument("--overwrite", action="store_true", default=OVERWRITE)
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--preview-rows", type=int, default=PREVIEW_ROWS)
    parser.add_argument("--summary-json", type=Path, default=SUMMARY_JSON)
    parser.add_argument("--api-key", default=API_KEY)
    parser.add_argument("--verbose", "-v", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    symbols = _split_items(args.symbols) if args.symbols else list(SYMBOLS)
    if args.symbols_file is not None:
        file_symbols = [
            line.split("#", 1)[0].strip()
            for line in args.symbols_file.read_text(encoding="utf-8").splitlines()
            if line.split("#", 1)[0].strip()
        ]
        symbols = file_symbols if not args.symbols else symbols + file_symbols

    datasets = tuple(_split_items(args.datasets)) if args.datasets else DATASETS
    dates = _split_items(args.dates) if args.dates else DATES
    end_date = args.end_date if args.end_date is not None else (
        END_DATE if args.start_date == START_DATE else args.start_date
    )

    api_key = resolve_api_key(args.api_key)
    if not api_key:
        logging.warning(
            "未检测到 CRYPTOHFTDATA_API_KEY（环境变量或 .env），将回退到免费限速模式。"
        )

    with DailyHFTDownloader(api_key=api_key) as downloader:
        batch_result = downloader.download_batch(
            symbols=symbols,
            start_date=args.start_date,
            end_date=end_date,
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
            summary_json=args.summary_json,
        )

    print(batch_result.summary_table())

    if args.preview_rows > 0:
        for day_result in batch_result.results:
            for ds_name, ds_result in day_result.datasets.items():
                if not ds_result.primary_paths:
                    continue
                print(
                    f"\n--- {day_result.symbol} | {day_result.date} | {ds_name} "
                    f"(共 {ds_result.rows:,} 行，预览前 {args.preview_rows} 行) ---"
                )
                print(ds_result.preview(args.preview_rows))

    if args.summary_json is not None:
        print(f"\n下载汇总已保存至: {args.summary_json.resolve()}")

    return 1 if batch_result.has_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
