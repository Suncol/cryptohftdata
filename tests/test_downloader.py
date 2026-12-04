"""Offline unit tests for hft_data_downloader."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from hft_data_downloader import (
    DEFAULT_DATASETS,
    DailyHFTDownloader,
    daily_parquet_path,
    find_bulk_files,
    inspect_parquet_files,
    iter_date_strings,
    load_env_file,
    merge_hourly_parquet_files,
    normalize_datasets,
    preview_parquet_files,
    resolve_api_key,
)
from hft_data_downloader.downloader import _group_contiguous_dates


class TestConfigAndDateHelpers(unittest.TestCase):
    def test_iter_date_strings_single_and_range(self) -> None:
        self.assertEqual(iter_date_strings("2026-11-26"), ["2026-11-26"])
        self.assertEqual(
            iter_date_strings("2026-11-24", "2026-11-26"),
            ["2026-11-24", "2026-11-25", "2026-11-26"],
        )
        with self.assertRaises(ValueError):
            iter_date_strings("2026-11-26", "2026-11-24")

    def test_group_contiguous_dates(self) -> None:
        spans = _group_contiguous_dates(
            ["2026-11-24", "2026-11-25", "2026-11-26", "2026-11-29", "2026-11-30"]
        )
        self.assertEqual(
            spans,
            [("2026-11-24", "2026-11-26"), ("2026-11-29", "2026-11-30")],
        )

    def test_normalize_datasets(self) -> None:
        self.assertEqual(
            normalize_datasets(["TRADES", "trades", "orderbook"]),
            ("trades", "orderbook"),
        )
        with self.assertRaises(ValueError):
            normalize_datasets(["unknown_ds"])

    def test_env_loading_and_key_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                '# comment\nCRYPTOHFTDATA_API_KEY="test-key-123"\n',
                encoding="utf-8",
            )
            old = os.environ.pop("CRYPTOHFTDATA_API_KEY", None)
            try:
                loaded_path = load_env_file(env_file)
                self.assertEqual(loaded_path, env_file)
                self.assertEqual(resolve_api_key(), "test-key-123")
                self.assertEqual(resolve_api_key("explicit-key"), "explicit-key")
            finally:
                os.environ.pop("CRYPTOHFTDATA_API_KEY", None)
                if old is not None:
                    os.environ["CRYPTOHFTDATA_API_KEY"] = old


class TestParquetInspectAndMerge(unittest.TestCase):
    def test_streaming_merge_handles_null_column_promotion_and_preview(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h0 = root / "h0.parquet"
            h1 = root / "h1.parquet"

            # Simulate an hour where order_count is all-null and another with floats
            t0 = pa.table(
                {
                    "received_time": pa.array([1, 2], type=pa.int64()),
                    "price": pa.array(["100.0", "100.5"], type=pa.string()),
                    "order_count": pa.array([None, None], type=pa.null()),
                }
            )
            t1 = pa.table(
                {
                    "received_time": pa.array([3, 4, 5], type=pa.int64()),
                    "price": pa.array(["101.0", "101.5", "102.0"], type=pa.string()),
                    "order_count": pa.array([1.0, 2.0, None], type=pa.float64()),
                }
            )
            pq.write_table(t0, h0)
            pq.write_table(t1, h1)

            rows, total_bytes = inspect_parquet_files([h0, h1])
            self.assertEqual(rows, 5)
            self.assertGreater(total_bytes, 0)

            preview = preview_parquet_files([h0, h1], n=3)
            self.assertEqual(len(preview), 3)
            self.assertEqual(list(preview["received_time"]), [1, 2, 3])

            merged = root / "merged.parquet"
            merge_hourly_parquet_files([h0, h1], merged, dataset="orderbook")
            m_rows, _ = inspect_parquet_files([merged])
            self.assertEqual(m_rows, 5)
            df = pd.read_parquet(merged)
            self.assertEqual(list(df["received_time"]), [1, 2, 3, 4, 5])
            self.assertEqual(df["order_count"].iloc[2], 1.0)

    def test_open_interest_merge_deduplicates_timestamp_keeping_last(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h0 = root / "oi0.parquet"
            h1 = root / "oi1.parquet"
            pd.DataFrame(
                {
                    "timestamp": [100, 200],
                    "sum_open_interest": ["10.0", "20.0"],
                }
            ).to_parquet(h0, index=False)
            pd.DataFrame(
                {
                    "timestamp": [200, 300],
                    "sum_open_interest": ["21.5", "30.0"],
                }
            ).to_parquet(h1, index=False)

            merged = root / "open_interest.parquet"
            merge_hourly_parquet_files([h0, h1], merged, dataset="open_interest")
            df = pd.read_parquet(merged)
            self.assertEqual(list(df["timestamp"]), [100, 200, 300])
            self.assertEqual(list(df["sum_open_interest"]), ["10.0", "21.5", "30.0"])


class TestDownloaderModesMocked(unittest.TestCase):
    def test_bulk_mode_with_merge_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "data"
            fake_client = MagicMock()
            fake_client.get_exchange_info.return_value = {
                "supported_data_types": list(DEFAULT_DATASETS)
            }

            def fake_download_bulk(
                *,
                exchange,
                data_type,
                start,
                end,
                symbols,
                dest,
                layout,
                **kwargs,
            ):
                root = Path(dest)
                for sym in symbols:
                    for ds in data_type:
                        if ds == "liquidations":
                            # Simulate an empty/quiet day with no files
                            continue
                        for hour in ("00", "01"):
                            path = (
                                root
                                / f"exchange={exchange}"
                                / f"data_type={ds}"
                                / f"date={start}"
                                / f"hour={hour}"
                                / f"{sym}.parquet"
                            )
                            path.parent.mkdir(parents=True, exist_ok=True)
                            pd.DataFrame(
                                {
                                    "timestamp": [int(hour) * 100 + 1, 200],
                                    "val": [1.0, 2.0],
                                }
                            ).to_parquet(path, index=False)
                return SimpleNamespace(transport="s3", failed=[])

            fake_client.download_bulk.side_effect = fake_download_bulk

            summary_path = Path(tmp) / "summary.json"
            with DailyHFTDownloader(client=fake_client) as dl:
                batch = dl.download_batch(
                    symbols=["BTCUSDT"],
                    start_date="2026-11-26",
                    output_dir=out_dir,
                    mode="bulk",
                    merge_daily=True,
                    summary_json=summary_path,
                )

            self.assertFalse(batch.has_failures)
            day_res = batch.results[0]
            self.assertEqual(day_res.datasets["trades"].status, "ok")
            self.assertEqual(day_res.datasets["trades"].rows, 4)
            # open_interest deduplicates timestamp=200 across hours 00 and 01 -> 3 rows
            self.assertEqual(day_res.datasets["open_interest"].rows, 3)
            self.assertEqual(day_res.datasets["liquidations"].status, "empty")
            self.assertTrue(summary_path.is_file())
            summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary_data["symbols"], ["BTCUSDT"])
            self.assertEqual(
                len(
                    find_bulk_files(
                        out_dir, "binance_futures", "BTCUSDT", "2026-11-26", "trades"
                    )
                ),
                2,
            )

    def test_dataframe_mode_skip_resume_and_error_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "data"
            fake_client = MagicMock()
            fake_client.get_exchange_info.return_value = {
                "supported_data_types": list(DEFAULT_DATASETS)
            }
            fake_client.get_trades.return_value = pd.DataFrame(
                {"received_time": [1, 2], "price": ["10", "11"]}
            )
            fake_client.get_mark_price.side_effect = RuntimeError("transient error")
            fake_client.get_liquidations.return_value = pd.DataFrame()

            with DailyHFTDownloader(client=fake_client) as dl:
                res1 = dl.download_symbol_day(
                    "BTCUSDT",
                    "2026-11-26",
                    datasets=("trades", "mark_price", "liquidations"),
                    output_dir=out_dir,
                    mode="dataframe",
                )

            self.assertEqual(res1.datasets["trades"].status, "ok")
            self.assertEqual(res1.datasets["trades"].rows, 2)
            self.assertEqual(res1.datasets["mark_price"].status, "failed")
            self.assertEqual(res1.datasets["liquidations"].status, "empty")
            self.assertTrue(
                daily_parquet_path(
                    out_dir, "binance_futures", "BTCUSDT", "2026-11-26", "trades"
                ).is_file()
            )

            # Second run should skip existing trades file without re-calling get_trades
            fake_client.get_trades.reset_mock()
            fake_client.get_mark_price.side_effect = None
            fake_client.get_mark_price.return_value = pd.DataFrame(
                {"received_time": [10], "mark_price": ["99.0"]}
            )

            with DailyHFTDownloader(client=fake_client) as dl:
                res2 = dl.download_symbol_day(
                    "BTCUSDT",
                    "2026-11-26",
                    datasets=("trades", "mark_price"),
                    output_dir=out_dir,
                    mode="dataframe",
                    overwrite=False,
                )

            fake_client.get_trades.assert_not_called()
            self.assertEqual(res2.datasets["trades"].status, "skipped")
            self.assertEqual(res2.datasets["trades"].rows, 2)
            self.assertEqual(res2.datasets["mark_price"].status, "ok")


if __name__ == "__main__":
    unittest.main()
