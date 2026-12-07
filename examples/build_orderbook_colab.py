"""Colab 增量盘口重建辅助脚本（将 Google Drive 原始增量盘口转为按日 Top-20 100ms 宽表）。

默认只读扫描 `/content/drive/MyDrive/data/cryptodata` 中已下载完成的日期，
输出按日单文件 Hive Parquet、状态 Checkpoint 与审计 JSON 到
`/content/drive/MyDrive/data/cryptodata_book_top20_100ms`，与下载任务完全解耦、支持随时中断断点续传。

用法示例（在 Colab 仓库目录 `/content/cryptohftdata` 下）：
    # 1) 仅预检可转换日期（不写入）
    uv run python examples/build_orderbook_colab.py --dry-run

    # 2) 先小批量试跑 5 天验证速度与质量
    uv run python examples/build_orderbook_colab.py --max-days 5 --verbose

    # 3) 增量追跑全部已下载完成的日期
    uv run python examples/build_orderbook_colab.py --verbose
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional, Sequence

from hft_data_downloader.orderbook import OrderbookBuildConfig, OrderbookBuilder

DEFAULT_DRIVE_ROOT = Path("/content/drive/MyDrive")
DEFAULT_INPUT_DIR = DEFAULT_DRIVE_ROOT / "data" / "cryptodata"
DEFAULT_OUTPUT_DIR = DEFAULT_DRIVE_ROOT / "data" / "cryptodata_book_top20_100ms"
DEFAULT_SYMBOLS = ("BTCUSDT", "ETHUSDT")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Incremental Colab runner for Top-20 100ms full orderbook reconstruction."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--exchange", default="binance_futures")
    parser.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--depth", type=int, default=20)
    parser.add_argument("--freq-ms", type=int, default=100)
    parser.add_argument("--engine", choices=("auto", "cpp", "python"), default="auto")
    parser.add_argument("--min-free-gib", type=float, default=15.0)
    parser.add_argument("--max-days", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-trailing-day", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if not args.input_dir.is_dir():
        print(
            f"[ERROR] Input directory not found: {args.input_dir}\n"
            "Please confirm Google Drive is mounted at /content/drive/MyDrive first.",
            file=sys.stderr,
        )
        return 2

    cfg = OrderbookBuildConfig(
        exchange=args.exchange,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        depth=args.depth,
        freq_ms=args.freq_ms,
        engine=args.engine,
        min_free_gib=args.min_free_gib,
        overwrite=args.overwrite,
        allow_trailing_day=args.allow_trailing_day,
    )
    builder = OrderbookBuilder(cfg)

    if args.dry_run:
        for sym in args.symbols:
            plan = builder.plan_symbol_dates(
                sym, start_date=args.start_date, end_date=args.end_date
            )
            counts: dict[str, int] = {}
            for item in plan:
                counts[item.action] = counts.get(item.action, 0) + 1
            print(f"[{sym}] total={len(plan)} summary={counts}")
        return 0

    result = builder.build_batch(
        symbols=args.symbols,
        start_date=args.start_date,
        end_date=args.end_date,
        max_days_per_symbol=args.max_days,
    )
    print(result.summary_table())
    return 1 if result.has_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
