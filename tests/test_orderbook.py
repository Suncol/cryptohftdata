"""Offline unit tests for full L2 orderbook reconstruction (Python & C++17 parity)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from hft_data_downloader.orderbook import (
    BookStatus,
    CppOrderbookEngine,
    OrderbookBuildConfig,
    OrderbookBuilder,
    PythonOrderbookEngine,
    audit_path,
    build_output_schema,
    checkpoint_path,
    daily_book_path,
    load_checkpoint,
    save_checkpoint,
    utc_day_bounds_ms,
)
from hft_data_downloader.orderbook import builder as builder_module
from hft_data_downloader.orderbook.cli import main as build_book_cli_main
from hft_data_downloader.orderbook.reader import table_to_raw_chunk


def _make_raw_table(rows: list[dict], *, include_order_count: bool = False) -> pa.Table:
    """Build a PyArrow Table matching CryptoHFTData raw orderbook Parquet schema."""
    fields = [
        pa.field("received_time", pa.int64(), nullable=False),
        pa.field("event_time", pa.int64(), nullable=False),
        pa.field("transaction_time", pa.int64(), nullable=True),
        pa.field("symbol", pa.string(), nullable=False),
        pa.field("event_type", pa.string(), nullable=False),
        pa.field("first_update_id", pa.int64(), nullable=True),
        pa.field("final_update_id", pa.int64(), nullable=True),
        pa.field("prev_final_update_id", pa.int64(), nullable=True),
        pa.field("last_update_id", pa.int64(), nullable=True),
        pa.field("side", pa.string(), nullable=False),
        pa.field("price", pa.string(), nullable=False),
        pa.field("quantity", pa.string(), nullable=False),
    ]
    if include_order_count:
        fields.append(pa.field("order_count", pa.int64(), nullable=True))

    schema = pa.schema(fields)
    cols: dict[str, list] = {f.name: [] for f in fields}
    for row in rows:
        cols["received_time"].append(row["received_time"])
        cols["event_time"].append(row["event_time"])
        cols["transaction_time"].append(row.get("transaction_time"))
        cols["symbol"].append(row.get("symbol", "BTCUSDT"))
        cols["event_type"].append(row["event_type"])
        cols["first_update_id"].append(row.get("first_update_id"))
        cols["final_update_id"].append(row.get("final_update_id"))
        cols["prev_final_update_id"].append(row.get("prev_final_update_id"))
        cols["last_update_id"].append(row.get("last_update_id"))
        cols["side"].append(row["side"])
        cols["price"].append(row["price"])
        cols["quantity"].append(row["quantity"])
        if include_order_count:
            cols["order_count"].append(row.get("order_count"))
    return pa.table(cols, schema=schema)


def _write_raw_hour(
    input_dir: Path,
    exchange: str,
    symbol: str,
    date_str: str,
    hour: int,
    rows: list[dict],
    *,
    include_order_count: bool = False,
) -> Path:
    dest = (
        input_dir
        / f"exchange={exchange}"
        / "data_type=orderbook"
        / f"date={date_str}"
        / f"hour={hour:02d}"
        / f"{symbol}.parquet"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(_make_raw_table(rows, include_order_count=include_order_count), dest)
    return dest


def _snap_rows(
    snap_u: int,
    event_time: int,
    bids: list[tuple[str, str]],
    asks: list[tuple[str, str]],
    *,
    received_time: int | None = None,
) -> list[dict]:
    rx = received_time if received_time is not None else event_time * 1_000_000
    out: list[dict] = []
    for p, q in asks:
        out.append(
            {
                "received_time": rx,
                "event_time": event_time,
                "event_type": "snapshot",
                "final_update_id": snap_u,
                "last_update_id": snap_u,
                "side": "ask",
                "price": p,
                "quantity": q,
            }
        )
    for p, q in bids:
        out.append(
            {
                "received_time": rx,
                "event_time": event_time,
                "event_type": "snapshot",
                "final_update_id": snap_u,
                "last_update_id": snap_u,
                "side": "bid",
                "price": p,
                "quantity": q,
            }
        )
    return out


def _upd_rows(
    U: int,
    u: int,
    pu: int,
    event_time: int,
    levels: list[tuple[str, str, str]],
    *,
    received_times: list[int] | None = None,
) -> list[dict]:
    rxs = received_times if received_times is not None else [event_time * 1_000_000 + 50_000_000]
    out: list[dict] = []
    for side, p, q in levels:
        for rx in rxs:
            out.append(
                {
                    "received_time": rx,
                    "event_time": event_time,
                    "transaction_time": event_time - 1,
                    "event_type": "update",
                    "first_update_id": U,
                    "final_update_id": u,
                    "prev_final_update_id": pu,
                    "last_update_id": None,
                    "side": side,
                    "price": p,
                    "quantity": q,
                }
            )
    return out


class TestOrderbookConfigAndSchema(unittest.TestCase):
    def test_schema_columns_and_validation(self) -> None:
        schema = build_output_schema(depth=20)
        self.assertEqual(len(schema), 6 + 20 * 4)
        self.assertEqual(schema.names[:6], [
            "timestamp_ms",
            "last_event_time",
            "last_received_time",
            "final_update_id",
            "book_status",
            "seconds_since_gap",
        ])
        self.assertEqual(schema.field("bid_price_0").type, pa.float64())
        self.assertEqual(schema.field("ask_qty_19").type, pa.float64())
        self.assertEqual(schema.field("book_status").type, pa.int8())

        with self.assertRaises(ValueError):
            OrderbookBuildConfig(freq_ms=70)  # does not evenly divide 86,400,000
        with self.assertRaises(ValueError):
            OrderbookBuildConfig(depth=25, max_book_levels=20)


class TestReplaySemanticsAndParity(unittest.TestCase):
    def _build_gauntlet_rows(self, t0: int) -> list[dict]:
        """Synthetic stress stream covering every real-world edge case."""
        rows: list[dict] = []
        # 1) Cold-start updates before first snapshot (3x collector duplicates!)
        rows.extend(
            _upd_rows(
                1001,
                1010,
                1000,
                t0 + 50,
                [("bid", "107100.10", "1.5"), ("ask", "107100.20", "2.0")],
                received_times=[
                    (t0 + 50) * 1_000_000 + 80_000_000,
                    (t0 + 50) * 1_000_000 + 60_000_000,  # earliest -> must win!
                    (t0 + 50) * 1_000_000 + 95_000_000,
                ],
            )
        )
        # 2) REST snapshot whose last_update_id=1015 straddles update [1011, 1020],
        #    AND snapshot event_time (t0+153) is 3ms AFTER the straddling update (t0+150)!
        rows.extend(
            _snap_rows(
                1015,
                t0 + 153,
                bids=[("107100.10", "1.0"), ("107100.00", "3.0"), ("107099.90", "4.0")],
                asks=[("107100.20", "2.5"), ("107100.30", "5.0"), ("107100.40", "6.0")],
            )
        )
        rows.extend(
            _upd_rows(
                1011,
                1020,
                1010,
                t0 + 150,
                [
                    ("bid", "107100.10", "0.000"),  # delete top bid
                    ("bid", "107100.05", "2.25"),   # insert new top bid
                    ("ask", "107100.20", "1.75"),   # update top ask
                ],
                received_times=[
                    (t0 + 150) * 1_000_000 + 70_000_000,
                    (t0 + 150) * 1_000_000 + 55_000_000,
                    (t0 + 150) * 1_000_000 + 90_000_000,
                ],
            )
        )
        # 3) No-op frame keeping sequence chain intact
        rows.extend(
            _upd_rows(
                1021,
                1030,
                1020,
                t0 + 250,
                [("noop", "", "")],
            )
        )
        # 4) Short gap (dt = 2000ms <= soft_gap_ms=5000ms, pu=1090 != 1030):
        #    Ask crashes down to 107099.95, crossing stale bids 107100.05 & 107100.00!
        #    Freshness sanitizer must prune the OLD bids (last_u <= 1020), keeping fresh ask (u=1100)!
        rows.extend(
            _upd_rows(
                1091,
                1100,
                1090,
                t0 + 2_250,
                [
                    ("ask", "107099.95", "8.0"),
                    ("bid", "107099.80", "1.0"),
                    ("bid", "107099.70", "1.0"),
                ],
            )
        )
        # 5) Continuous updates for soft_recovery_ms (3000ms in test config) -> returns to OK_CONTINUOUS
        rows.extend(
            _upd_rows(
                1101,
                1110,
                1100,
                t0 + 4_000,
                [("ask", "107100.00", "4.0")],
            )
        )
        rows.extend(
            _upd_rows(
                1111,
                1120,
                1110,
                t0 + 5_500,  # 3250ms since gap >= 3000ms recovery, >= 3 levels both sides!
                [("bid", "107099.90", "4.5")],
            )
        )
        # 6) Long gap (dt = 10000ms > soft_gap_ms=5000ms, pu=2000 != 1120) -> HARD RESET + WARMING_UP
        #    Also note t0+5500..t0+15500 exceeds stale_ms=3000ms -> intermediate STALE_NO_UPDATE rows!
        rows.extend(
            _upd_rows(
                2001,
                2010,
                2000,
                t0 + 15_500,
                [
                    ("bid", "106500.00", "1.0"),
                    ("bid", "106499.90", "2.0"),
                    ("bid", "106499.80", "3.0"),
                    ("ask", "106500.10", "1.0"),
                    ("ask", "106500.20", "2.0"),
                    ("ask", "106500.30", "3.0"),
                ],
            )
        )
        # 7) Warmup completes after warmup_ms=4000ms
        rows.extend(
            _upd_rows(
                2011,
                2020,
                2010,
                t0 + 19_600,
                [("bid", "106500.05", "0.5")],
            )
        )
        return rows

    def test_gauntlet_semantics_and_cpp_python_bit_for_bit_parity(self) -> None:
        t0, _ = utc_day_bounds_ms("2025-06-28")
        cfg_py = OrderbookBuildConfig(
            depth=3,
            freq_ms=100,
            soft_gap_ms=5_000,
            soft_recovery_ms=3_000,
            warmup_ms=4_000,
            stale_ms=3_000,
            max_book_levels=10,
            engine="python",
        )
        cfg_cpp = OrderbookBuildConfig(
            depth=3,
            freq_ms=100,
            soft_gap_ms=5_000,
            soft_recovery_ms=3_000,
            warmup_ms=4_000,
            stale_ms=3_000,
            max_book_levels=10,
            engine="cpp",
        )

        raw_tbl = _make_raw_table(self._build_gauntlet_rows(t0), include_order_count=True)
        chunk = table_to_raw_chunk(raw_tbl, price_scale=cfg_py.price_scale)
        grid_end = t0 + 21_000

        with PythonOrderbookEngine(cfg_py) as py_eng, CppOrderbookEngine(cfg_cpp) as cpp_eng:
            py_res = py_eng.process_chunk(chunk, next_grid_ms=t0, grid_end_ms=grid_end)
            py_tail = py_eng.flush_grid_until(next_grid_ms=py_res.next_grid_ms, grid_end_ms=grid_end)
            py_tbl = pa.concat_tables([py_res.to_arrow_table(3), py_tail.to_arrow_table(3)])
            py_ckpt = py_eng.export_checkpoint("binance_futures", "BTCUSDT", "2025-06-28")

            cpp_res = cpp_eng.process_chunk(chunk, next_grid_ms=t0, grid_end_ms=grid_end)
            cpp_tail = cpp_eng.flush_grid_until(next_grid_ms=cpp_res.next_grid_ms, grid_end_ms=grid_end)
            cpp_tbl = pa.concat_tables([cpp_res.to_arrow_table(3), cpp_tail.to_arrow_table(3)])
            cpp_ckpt = cpp_eng.export_checkpoint("binance_futures", "BTCUSDT", "2025-06-28")

        # 1) Exact C++ vs Python bit-for-bit parity on Arrow Table, metrics, and checkpoints!
        self.assertTrue(cpp_tbl.equals(py_tbl), "C++17 and Python output tables diverged!")
        self.assertEqual(cpp_res.metrics, py_res.metrics)
        self.assertEqual(cpp_ckpt.last_applied_u, py_ckpt.last_applied_u)
        self.assertEqual(cpp_ckpt.base_status, py_ckpt.base_status)
        self.assertEqual(cpp_ckpt.last_gap_ts_ms, py_ckpt.last_gap_ts_ms)
        np.testing.assert_array_equal(cpp_ckpt.bids_ticks, py_ckpt.bids_ticks)
        np.testing.assert_array_equal(cpp_ckpt.bids_qty, py_ckpt.bids_qty)
        np.testing.assert_array_equal(cpp_ckpt.bids_last_u, py_ckpt.bids_last_u)
        np.testing.assert_array_equal(cpp_ckpt.asks_ticks, py_ckpt.asks_ticks)
        np.testing.assert_array_equal(cpp_ckpt.asks_qty, py_ckpt.asks_qty)
        np.testing.assert_array_equal(cpp_ckpt.asks_last_u, py_ckpt.asks_last_u)

        # 2) Verify semantic invariants on specific timestamps
        df = cpp_tbl.to_pandas()
        self.assertEqual(len(df), 210)  # 21s / 100ms

        # Row 0 (t0+0): before first event -> WARMING_UP, nulls
        self.assertEqual(df.loc[0, "book_status"], int(BookStatus.WARMING_UP))
        self.assertTrue(np.isnan(df.loc[0, "bid_price_0"]))

        # Row 1 (t0+100): reflects cold-start 3x-deduped event at t0+50 with MIN received_time
        self.assertEqual(df.loc[1, "last_received_time"], (t0 + 50) * 1_000_000 + 60_000_000)
        self.assertAlmostEqual(df.loc[1, "bid_price_0"], 107100.10, places=6)
        self.assertEqual(df.loc[1, "book_status"], int(BookStatus.WARMING_UP))

        # Row 2 (t0+200): reflects snapshot 1015 + straddling update 1020 at t0+150 -> OK_ANCHORED!
        self.assertEqual(df.loc[2, "book_status"], int(BookStatus.OK_ANCHORED))
        self.assertTrue(np.isnan(df.loc[2, "seconds_since_gap"]))  # null when cleanly anchored
        self.assertEqual(df.loc[2, "final_update_id"], 1020)
        self.assertAlmostEqual(df.loc[2, "bid_price_0"], 107100.05, places=6)
        self.assertAlmostEqual(df.loc[2, "bid_qty_0"], 2.25, places=6)
        self.assertAlmostEqual(df.loc[2, "bid_price_1"], 107100.00, places=6)
        self.assertAlmostEqual(df.loc[2, "ask_price_0"], 107100.20, places=6)
        self.assertAlmostEqual(df.loc[2, "ask_qty_0"], 1.75, places=6)

        # Row 3 (t0+300): noop advanced final_update_id=1030 while keeping book intact & anchored
        self.assertEqual(df.loc[3, "final_update_id"], 1030)
        self.assertEqual(df.loc[3, "book_status"], int(BookStatus.OK_ANCHORED))
        self.assertEqual(cpp_res.metrics.noop_events, 1)

        # Row 23 (t0+2300): after short gap at t0+2250 -> SOFT_GAP_RECOVERING, crossed bids pruned!
        self.assertEqual(df.loc[23, "book_status"], int(BookStatus.SOFT_GAP_RECOVERING))
        self.assertAlmostEqual(df.loc[23, "ask_price_0"], 107099.95, places=6)
        self.assertAlmostEqual(df.loc[23, "bid_price_0"], 107099.90, places=6)
        self.assertGreater(df.loc[23, "ask_price_0"], df.loc[23, "bid_price_0"])
        self.assertEqual(cpp_res.metrics.soft_gaps, 1)
        self.assertEqual(cpp_res.metrics.crossed_pruned_levels, 2)  # 107100.05 & 107100.00 pruned

        # Row 56 (t0+5600): soft gap recovered -> OK_CONTINUOUS
        self.assertEqual(df.loc[56, "book_status"], int(BookStatus.OK_CONTINUOUS))

        # Row 100 (t0+10000): > 3000ms since last event (t0+5500) -> STALE_NO_UPDATE
        self.assertEqual(df.loc[100, "book_status"], int(BookStatus.STALE_NO_UPDATE))

        # Row 156 (t0+15600): after long gap hard reset at t0+15500 -> WARMING_UP, old 107k levels wiped!
        self.assertEqual(df.loc[156, "book_status"], int(BookStatus.WARMING_UP))
        self.assertAlmostEqual(df.loc[156, "bid_price_0"], 106500.00, places=6)
        self.assertAlmostEqual(df.loc[156, "ask_price_0"], 106500.10, places=6)
        self.assertEqual(cpp_res.metrics.hard_resets, 1)

        # Row 197 (t0+19700): warmup completed (>= 4000ms & >= 3 levels/side) -> OK_CONTINUOUS
        self.assertEqual(df.loc[197, "book_status"], int(BookStatus.OK_CONTINUOUS))
        self.assertAlmostEqual(df.loc[197, "bid_price_0"], 106500.05, places=6)

        # Global invariant: zero crossed rows anywhere!
        valid = df["bid_price_0"].notna() & df["ask_price_0"].notna()
        self.assertFalse((df.loc[valid, "bid_price_0"] >= df.loc[valid, "ask_price_0"]).any())

    def test_non_monotonic_interleaved_update_ids(self) -> None:
        t0, _ = utc_day_bounds_ms("2025-07-02")
        rows: list[dict] = []
        # Out-of-order updates: u=20 arrives before u=10, then extra duplicate of u=20 arrives
        rows.extend(_upd_rows(11, 20, 10, t0 + 200, [("bid", "100.50", "5.0")]))
        rows.extend(_upd_rows(1, 10, 0, t0 + 100, [("bid", "100.00", "2.0"), ("ask", "101.00", "3.0")]))
        rows.extend(
            _upd_rows(
                11,
                20,
                10,
                t0 + 200,
                [("bid", "100.50", "5.0")],
                received_times=[(t0 + 200) * 1_000_000 + 1_000_000],  # earlier rx
            )
        )
        chunk = table_to_raw_chunk(_make_raw_table(rows))
        cfg_py = OrderbookBuildConfig(depth=2, freq_ms=100, engine="python")
        cfg_cpp = OrderbookBuildConfig(depth=2, freq_ms=100, engine="cpp")

        with PythonOrderbookEngine(cfg_py) as py_e, CppOrderbookEngine(cfg_cpp) as cpp_e:
            r_py = py_e.process_chunk(chunk, next_grid_ms=t0, grid_end_ms=t0 + 400)
            f_py = py_e.flush_grid_until(next_grid_ms=r_py.next_grid_ms, grid_end_ms=t0 + 400)
            t_py = pa.concat_tables([r_py.to_arrow_table(2), f_py.to_arrow_table(2)])

            r_cpp = cpp_e.process_chunk(chunk, next_grid_ms=t0, grid_end_ms=t0 + 400)
            f_cpp = cpp_e.flush_grid_until(next_grid_ms=r_cpp.next_grid_ms, grid_end_ms=t0 + 400)
            t_cpp = pa.concat_tables([r_cpp.to_arrow_table(2), f_cpp.to_arrow_table(2)])

        self.assertTrue(t_cpp.equals(t_py))
        self.assertEqual(r_cpp.metrics.soft_gaps, 0)
        self.assertEqual(r_cpp.metrics.hard_resets, 0)
        df = t_cpp.to_pandas()
        self.assertAlmostEqual(df.loc[1, "bid_price_0"], 100.00)
        self.assertAlmostEqual(df.loc[2, "bid_price_0"], 100.50)
        self.assertEqual(df.loc[2, "last_received_time"], (t0 + 200) * 1_000_000 + 1_000_000)


class TestCrossDaySpilloverCheckpointsAndBuilder(unittest.TestCase):
    def test_cross_day_spillover_and_checkpoint_bit_for_bit_equivalence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_dir = root / "raw"
            out_cont = root / "out_continuous"
            out_resumed = root / "out_resumed"

            d1 = "2025-06-30"
            d2 = "2025-07-01"
            d1_start, d1_end = utc_day_bounds_ms(d1)
            d2_start, d2_end = utc_day_bounds_ms(d2)
            self.assertEqual(d1_end, d2_start)

            # Day 1 hour=22 & hour=23: anchored snapshot + updates up to 23:59:59.850 (12-column schema)
            h22_rows = _snap_rows(
                5000,
                d1_end - 3_600_000 - 10_000,
                bids=[("100000.00", "5.0"), ("99999.90", "6.0")],
                asks=[("100000.10", "4.0"), ("100000.20", "7.0")],
            )
            _write_raw_hour(in_dir, "binance_futures", "BTCUSDT", d1, 22, h22_rows, include_order_count=False)

            h23_rows = _upd_rows(
                5001,
                5010,
                5000,
                d1_end - 150,  # 23:59:59.850
                [("bid", "100000.00", "9.0")],
            )
            _write_raw_hour(in_dir, "binance_futures", "BTCUSDT", d1, 23, h23_rows, include_order_count=False)

            # Day 2 hour=00 (13-column schema with order_count!):
            #   First update has event_time = 23:59:59.900 (Day 1 spillover! received_time is Day 2 00:00:00.020)
            #   Second update has event_time = 00:00:00.050 (Day 2)
            h00_rows = _upd_rows(
                5011,
                5020,
                5010,
                d1_end - 100,  # EXACTLY 23:59:59.900 -> MUST appear in Day 1's final row!
                [("ask", "100000.10", "1.25")],
                received_times=[d2_start * 1_000_000 + 20_000_000],
            )
            h00_rows.extend(
                _upd_rows(
                    5021,
                    5030,
                    5020,
                    d2_start + 50,
                    [("bid", "100000.05", "3.50")],
                    received_times=[d2_start * 1_000_000 + 170_000_000],
                )
            )
            _write_raw_hour(in_dir, "binance_futures", "BTCUSDT", d2, 0, h00_rows, include_order_count=True)

            # Use freq_ms=100, depth=2, allow_trailing_day=True so Day 2 also builds cleanly
            common_kwargs = dict(
                exchange="binance_futures",
                input_dir=in_dir,
                depth=2,
                freq_ms=100,
                row_group_size=100_000,
                min_free_gib=0.0,
                allow_trailing_day=True,
                engine="cpp",
            )

            # Run A: continuous single pass over Day 1 + Day 2
            res_a = OrderbookBuilder(OrderbookBuildConfig(output_dir=out_cont, **common_kwargs)).build_batch(
                ["BTCUSDT"]
            )
            self.assertEqual(res_a.built_days, 2)
            self.assertFalse(res_a.has_failures)

            # Run B: build Day 1 ONLY -> stop -> build Day 2 from persisted Checkpoint
            # Also exercise prefetch_workers=3 to verify bit-for-bit parity with sequential reads!
            builder_b = OrderbookBuilder(
                OrderbookBuildConfig(output_dir=out_resumed, prefetch_workers=3, **common_kwargs)
            )
            res_b1 = builder_b.build_batch(["BTCUSDT"], max_days_per_symbol=1)
            self.assertEqual(res_b1.built_days, 1)
            self.assertTrue(checkpoint_path(out_resumed, "binance_futures", "BTCUSDT", d1).is_file())

            # Second run must skip Day 1 and resume Day 2 from Day 1's disk checkpoint
            res_b2 = builder_b.build_batch(["BTCUSDT"])
            self.assertEqual(res_b2.skipped_days, 1)
            self.assertEqual(res_b2.built_days, 1)
            self.assertTrue(res_b2.results[1].used_prev_checkpoint)

            # Compare Day 1 and Day 2 Parquets BIT-FOR-BIT!
            for d in (d1, d2):
                pa_path = daily_book_path(out_cont, "binance_futures", "BTCUSDT", d, depth=2, freq_ms=100)
                pb_path = daily_book_path(out_resumed, "binance_futures", "BTCUSDT", d, depth=2, freq_ms=100)
                ta = pq.read_table(pa_path)
                tb = pq.read_table(pb_path)
                self.assertEqual(ta.num_rows, 864_000)
                self.assertTrue(ta.equals(tb), f"Mismatch between continuous & checkpoint-resumed output on {d}")

            # Verify Day 1 final row (23:59:59.900) captured Day 2 hour=00 spillover u=5020!
            t_d1 = pq.read_table(daily_book_path(out_resumed, "binance_futures", "BTCUSDT", d1, depth=2, freq_ms=100))
            last_row = t_d1.slice(t_d1.num_rows - 1, 1).to_pydict()
            self.assertEqual(last_row["timestamp_ms"][0], d1_end - 100)
            self.assertEqual(last_row["final_update_id"][0], 5020)
            self.assertAlmostEqual(last_row["ask_qty_0"][0], 1.25)
            self.assertEqual(last_row["book_status"][0], int(BookStatus.OK_ANCHORED))

            # Verify Day 2 row 0 (00:00:00.000) still has u=5020 (NOT double-applied or gapped!),
            # and row 1 (00:00:00.100) has u=5030 with bid_price_0=100000.05!
            t_d2 = pq.read_table(daily_book_path(out_resumed, "binance_futures", "BTCUSDT", d2, depth=2, freq_ms=100))
            head_d2 = t_d2.slice(0, 2).to_pydict()
            self.assertEqual(head_d2["final_update_id"][0], 5020)
            self.assertEqual(head_d2["book_status"][0], int(BookStatus.OK_ANCHORED))
            self.assertEqual(head_d2["final_update_id"][1], 5030)
            self.assertAlmostEqual(head_d2["bid_price_0"][1], 100000.05)
            self.assertEqual(head_d2["book_status"][1], int(BookStatus.OK_ANCHORED))

            # Verify audit JSON was saved cleanly
            aud = json.loads(audit_path(out_resumed, "binance_futures", "BTCUSDT", d2).read_text(encoding="utf-8"))
            self.assertEqual(aud["status"], "ok")
            self.assertEqual(aud["soft_gaps"], 0)
            self.assertEqual(aud["hard_resets"], 0)
            self.assertEqual(aud["crossed_output_rows"], 0)

    def test_inflight_part_guard_and_cli_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_dir = root / "raw"
            out_dir = root / "out"
            d1_start, _ = utc_day_bounds_ms("2025-07-01")
            d2_start, _ = utc_day_bounds_ms("2025-07-02")

            _write_raw_hour(
                in_dir,
                "binance_futures",
                "BTCUSDT",
                "2025-07-01",
                0,
                _upd_rows(1, 2, 0, d1_start + 50, [("bid", "100.0", "1.0"), ("ask", "101.0", "1.0")]),
            )
            h00_d2 = _write_raw_hour(
                in_dir,
                "binance_futures",
                "BTCUSDT",
                "2025-07-02",
                0,
                _upd_rows(3, 4, 2, d2_start + 50, [("bid", "100.0", "2.0")]),
            )
            # Simulate downloader still writing BTCUSDT.parquet.part in 2025-07-02/hour=01
            part_dir = h00_d2.parent.parent / "hour=01"
            part_dir.mkdir(parents=True, exist_ok=True)
            (part_dir / "BTCUSDT.parquet.part").write_bytes(b"inflight")

            cfg = OrderbookBuildConfig(
                input_dir=in_dir,
                output_dir=out_dir,
                depth=2,
                freq_ms=1000,
                min_free_gib=0.0,
            )
            plan = OrderbookBuilder(cfg).plan_symbol_dates("BTCUSDT")
            self.assertEqual([(p.date, p.action) for p in plan], [
                ("2025-07-01", "build"),
                ("2025-07-02", "defer_inflight"),
            ])

            # Test CLI --dry-run exit code 0
            rc = build_book_cli_main([
                "--input-dir", str(in_dir),
                "--output-dir", str(out_dir),
                "--symbols", "BTCUSDT",
                "--depth", "2",
                "--freq-ms", "1000",
                "--dry-run",
            ])
            self.assertEqual(rc, 0)

    def test_checkpoint_roundtrip_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.ckpt.npz"
            cfg = OrderbookBuildConfig(depth=2, engine="python")
            t0, _ = utc_day_bounds_ms("2025-07-03")
            chunk = table_to_raw_chunk(
                _make_raw_table(
                    _snap_rows(999, t0 + 100, bids=[("100.0", "1.5")], asks=[("100.5", "2.5")])
                )
            )
            with PythonOrderbookEngine(cfg) as eng:
                eng.process_chunk(chunk, next_grid_ms=t0, grid_end_ms=t0 + 200)
                ckpt = eng.export_checkpoint("binance_futures", "BTCUSDT", "2025-07-03")
            save_checkpoint(ckpt, p)
            loaded = load_checkpoint(p)
            self.assertEqual(loaded.last_applied_u, 999)
            self.assertEqual(loaded.base_status, int(BookStatus.OK_ANCHORED))
            np.testing.assert_array_equal(loaded.bids_ticks, ckpt.bids_ticks)
            np.testing.assert_array_equal(loaded.asks_qty, ckpt.asks_qty)


class TestResumeIntegrity(unittest.TestCase):
    symbol = "BTCUSDT"
    day = "2025-07-01"
    following = "2025-07-02"

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.cfg = OrderbookBuildConfig(
            input_dir=root / "raw", output_dir=root / "out", staging_dir=root / "stage",
            engine="python", depth=1, freq_ms=3_600_000, min_free_gib=0, allow_trailing_day=True,
        )
        self.builder = OrderbookBuilder(self.cfg)
        self.paths = (self.cfg.output_dir, self.cfg.exchange, self.symbol, self.day)
        self.book = daily_book_path(*self.paths, depth=1, freq_ms=self.cfg.freq_ms)
        self.audit = audit_path(*self.paths)
        self.ckpt = checkpoint_path(*self.paths)
        self.write_snapshot("1.0")
        t, _ = utc_day_bounds_ms(self.following)
        _write_raw_hour(
            self.cfg.input_dir, self.cfg.exchange, self.symbol, self.following, 0,
            _upd_rows(11, 12, 10, t + 50, [("ask", "101", "2")]),
        )
        self.assertEqual(self.build().built_days, 1)

    def write_snapshot(self, qty: str) -> None:
        t, _ = utc_day_bounds_ms(self.day)
        _write_raw_hour(
            self.cfg.input_dir, self.cfg.exchange, self.symbol, self.day, 0,
            _snap_rows(10, t + 50, [("100", qty)], [("101", "1")]),
        )

    def build(self, day=None, **overrides):
        builder = OrderbookBuilder(replace(self.cfg, **overrides))
        return builder.build_batch([self.symbol], dates=[day or self.day])

    def action(self) -> str:
        return self.builder.plan_symbol_dates(self.symbol, dates=[self.day])[0].action

    def test_skip_never_opens_parquet_or_scans_raw_hours(self) -> None:
        original = self.audit.read_bytes()
        with (
            patch.object(pq, "ParquetFile", side_effect=AssertionError),
            patch.object(pq, "read_metadata", side_effect=AssertionError),
            patch.object(pq, "read_table", side_effect=AssertionError),
            patch.object(builder_module, "find_hourly_orderbook_files", side_effect=AssertionError),
            patch.object(builder_module, "find_next_day_h00", side_effect=AssertionError),
        ):
            self.assertEqual(self.action(), "skip_existing")
            result = self.build().results[0]
        self.assertEqual(result.status, "skipped")
        self.assertEqual(result.emitted_rows, 24)
        self.assertEqual(result.output_bytes, self.book.stat().st_size)
        self.assertEqual(result.input_hours_found, 1)
        self.assertEqual(self.audit.read_bytes(), original)

    def test_partial_files_and_bad_audit_require_rebuild(self) -> None:
        for path in (self.book, self.ckpt, self.audit):
            for damage in ("missing", "empty", "truncated"):
                with self.subTest(file=path.name, damage=damage):
                    if damage == "missing":
                        path.unlink()
                    else:
                        path.write_bytes(path.read_bytes()[:0 if damage == "empty" else 15])
                    self.assertEqual(self.action(), "build")
                    self.assertEqual(self.build().built_days, 1)
                    self.assertEqual(self.action(), "skip_existing")

    def test_audit_identity_and_counts_must_match(self) -> None:
        good = json.loads(self.audit.read_text())
        for key, bad in (
            ("status", "failed"), ("symbol", "ETHUSDT"), ("exchange", "other"),
            ("date", self.following), ("depth", 2), ("freq_ms", 100),
            ("emitted_rows", 23), ("output_bytes", 42), ("crossed_output_rows", 1),
            ("input_hours_found", "1"), ("snapshots_applied", None),
            ("used_prev_checkpoint", 0), ("status_counts", {"OK_ANCHORED": 2}),
            ("checkpoint_sha256", "0" * 64),
        ):
            with self.subTest(key=key):
                self.audit.write_text(json.dumps({**good, key: bad}))
                self.assertEqual(self.action(), "build")
        for malformed in ("{", "null", "[]", "{}"):
            self.audit.write_text(malformed)
            self.assertEqual(self.action(), "build")

    def make_legacy(self, path: Path) -> None:
        audit = json.loads(path.read_text())
        for key in ("checkpoint_sha256", "prev_checkpoint_sha256", "replay_config", "output_mtime_ns"):
            audit.pop(key, None)
        path.write_text(json.dumps(audit))

    def test_legacy_audit_requires_a_valid_matching_checkpoint(self) -> None:
        self.make_legacy(self.audit)
        with patch.object(pq, "ParquetFile", side_effect=AssertionError):
            self.assertEqual(self.build().skipped_days, 1)
        original = load_checkpoint(self.ckpt)
        for bad in (
            replace(original, symbol="ETHUSDT"), replace(original, date=self.following),
            replace(original, exchange="other"), replace(original, price_scale=1),
            replace(original, base_status=99), replace(original, version=77),
            replace(original, bids_qty=np.empty(0)), replace(original, asks_qty=np.array([np.nan])),
            replace(original, asks_ticks=original.asks_ticks.reshape(-1, 1)),
        ):
            save_checkpoint(bad, self.ckpt)
            self.assertEqual(self.action(), "build")

    def test_failed_overwrite_cannot_reuse_old_success_audit(self) -> None:
        for step in ("save_checkpoint", "save_audit_json"):
            with self.subTest(step=step), patch.object(builder_module, step, side_effect=OSError("full")):
                with self.assertLogs(builder_module.logger, level="ERROR"):
                    self.assertEqual(self.build(overwrite=True).failed_days, 1)
                self.assertFalse(self.audit.exists())
                self.assertEqual(self.action(), "build")
            self.assertEqual(self.build().built_days, 1)

    def test_previous_checkpoint_corruption_is_an_isolated_failure(self) -> None:
        payload = bytearray(self.ckpt.read_bytes())
        payload[len(payload) // 2] ^= 1
        self.ckpt.write_bytes(payload)
        self.assertEqual(self.action(), "build")
        result = self.build(self.following)
        self.assertEqual(result.failed_days, 1)
        self.assertIn(self.day, result.results[0].error)
        self.assertEqual(self.builder.build_batch([self.symbol]).built_days, 2)
        self.assertEqual(self.builder.build_batch([self.symbol]).skipped_days, 2)

    def test_updated_parent_invalidates_dependent_day_across_runs(self) -> None:
        self.assertEqual(self.build(self.following).built_days, 1)
        self.write_snapshot("7.0")
        self.assertEqual(self.build(overwrite=True).built_days, 1)
        self.assertEqual(self.build(self.following).built_days, 1)
        path = daily_book_path(*self.paths[:3], self.following, depth=1, freq_ms=self.cfg.freq_ms)
        self.assertEqual(pq.read_table(path)["bid_qty_0"][0].as_py(), 7.0)
        self.assertEqual(self.builder.build_batch([self.symbol]).skipped_days, 2)

    def test_replay_settings_and_trailing_day_are_checked(self) -> None:
        self.assertEqual(self.build(prefetch_workers=2).skipped_days, 1)
        self.assertEqual(self.build(stale_ms=42).built_days, 1)
        self.assertEqual(self.build(stale_ms=42).skipped_days, 1)
        self.assertEqual(self.build(self.following, stale_ms=42).built_days, 1)
        result = self.build(self.following, stale_ms=42, allow_trailing_day=False)
        self.assertEqual(result.deferred[0].action, "defer_no_next_day")

    def test_trailing_day_is_revisited_when_lookahead_arrives(self) -> None:
        self.assertEqual(self.build(self.following).built_days, 1)
        self.assertEqual(self.build(self.following).skipped_days, 1)
        day3 = "2025-07-03"
        t, _ = utc_day_bounds_ms(day3)
        _write_raw_hour(
            self.cfg.input_dir, self.cfg.exchange, self.symbol, day3, 0,
            _upd_rows(13, 14, 12, t - 50, [("bid", "100", "3")]),
        )
        self.assertEqual(self.build(day3).failed_days, 1)
        result = self.builder.build_batch([self.symbol])
        self.assertEqual([day.status for day in result.results], ["skipped", "ok", "ok"])
        self.assertTrue(result.results[1].used_next_day_spillover)
        self.assertEqual(self.builder.build_batch([self.symbol]).skipped_days, 3)

    def test_legacy_child_of_replaced_parent_is_not_reused(self) -> None:
        self.assertEqual(self.build(self.following).built_days, 1)
        child = audit_path(*self.paths[:3], self.following)
        self.make_legacy(child)
        self.assertEqual(self.build(self.following).skipped_days, 1)
        self.write_snapshot("5.0")
        self.assertEqual(self.build(overwrite=True).built_days, 1)
        # Make the write order unambiguous even on a coarse filesystem.
        os.utime(child, (1, 1))
        self.assertEqual(self.build(self.following).built_days, 1)

    def test_same_size_replacement_and_inflight_guards(self) -> None:
        os.utime(self.book, (1, 1))
        self.assertEqual(self.action(), "build")
        part = next(self.cfg.input_dir.rglob("date=2025-07-01/hour=00")).joinpath("BTCUSDT.parquet.part")
        part.write_bytes(b"partial")
        self.assertEqual(self.action(), "defer_inflight")
        self.assertEqual(self.build().deferred[0].action, "defer_inflight")
        part.unlink()
        self.assertTrue(self.build(min_free_gib=1e12).stopped_low_disk)
        self.assertEqual(self.build().built_days, 1)

    def test_short_delivery_is_never_committed(self) -> None:
        def truncate(src, dest):
            dest.write_bytes(src.read_bytes()[:32])
            src.unlink()

        with patch.object(builder_module, "_atomic_deliver_file", side_effect=truncate):
            with self.assertLogs(builder_module.logger, level="ERROR"):
                self.assertEqual(self.build(overwrite=True).failed_days, 1)
        self.assertFalse(self.audit.exists())
        self.assertEqual(self.build().built_days, 1)

    def test_partial_checkpoint_write_never_gets_a_success_audit(self) -> None:
        def truncate(state, dest):
            dest.write_bytes(b"partial")

        with patch.object(builder_module, "save_checkpoint", side_effect=truncate):
            with self.assertLogs(builder_module.logger, level="ERROR"):
                self.assertEqual(self.build(overwrite=True).failed_days, 1)
        self.assertFalse(self.audit.exists())
        self.assertEqual(self.build().built_days, 1)

    def test_read_error_stops_only_affected_symbol_without_overwriting(self) -> None:
        other = "ETHUSDT"
        t, _ = utc_day_bounds_ms(self.day)
        rows = _snap_rows(10, t + 50, [("100", "1")], [("101", "1")])
        for row in rows:
            row["symbol"] = other
        _write_raw_hour(self.cfg.input_dir, self.cfg.exchange, other, self.day, 0, rows)
        original = self.audit.read_bytes()
        read = Path.read_text

        def flaky(path, *args, **kwargs):
            if path == self.audit:
                raise OSError("Drive unavailable")
            return read(path, *args, **kwargs)

        with patch.object(Path, "read_text", flaky):
            result = self.builder.build_batch([self.symbol, other], dates=[self.day])
        self.assertEqual([r.status for r in result.results], ["failed", "ok"])
        self.assertIn("Drive unavailable", result.results[0].error)
        self.assertEqual(self.audit.read_bytes(), original)

    def test_invalid_output_without_raw_input_is_not_a_successful_empty_day(self) -> None:
        self.book.write_bytes(b"broken")
        raw = next(self.cfg.input_dir.rglob("date=2025-07-01/hour=00/BTCUSDT.parquet"))
        raw.unlink()
        self.assertEqual(self.action(), "invalid_output")
        self.assertEqual(self.build().failed_days, 1)
        raw.with_suffix(".parquet.part").touch()
        self.assertEqual(self.action(), "defer_inflight")

    def add_second_hour(self) -> Path:
        start, _ = utc_day_bounds_ms(self.day)
        hour = _write_raw_hour(
            self.cfg.input_dir,
            self.cfg.exchange,
            self.symbol,
            self.day,
            1,
            _upd_rows(11, 11, 10, start + 3_600_050, [("bid", "100", "5")]),
        )
        self.assertEqual(self.build(overwrite=True).results[0].input_hours_found, 2)
        return hour

    def test_scan_error_during_repair_preserves_existing_output(self) -> None:
        self.add_second_hour()
        self.ckpt.write_bytes(b"broken")
        original = self.book.read_bytes(), self.audit.read_bytes()
        scan = os.scandir
        for suffix in (
            f"date={self.day}",
            f"date={self.day}/hour=01",
            f"date={self.following}/hour=00",
        ):

            def flaky(path):
                if str(path).endswith(suffix):
                    raise OSError("Drive unavailable")
                return scan(path)

            with self.subTest(suffix=suffix), patch.object(os, "scandir", flaky):
                self.assertEqual(self.action(), "invalid_output")
                result = self.build()
                self.assertEqual(result.failed_days, 1)
                self.assertIn("Drive unavailable", result.results[0].error)
                self.assertEqual((self.book.read_bytes(), self.audit.read_bytes()), original)
        self.assertEqual(self.build().built_days, 1)
        self.assertEqual(self.action(), "skip_existing")

    def test_repair_cannot_silently_drop_an_hour_used_before(self) -> None:
        hour = self.add_second_hour()
        self.ckpt.write_bytes(b"broken")
        original = self.book.read_bytes(), self.audit.read_bytes()
        hour.parent.rename(hour.parent.with_name("hour=02"))
        # Same number of hours but a different hour is missing.
        self.assertEqual(self.action(), "invalid_output")
        (hour.parent.with_name("hour=02") / hour.name).unlink()
        self.assertEqual(self.action(), "invalid_output")
        self.assertEqual(self.build().failed_days, 1)
        self.assertEqual((self.book.read_bytes(), self.audit.read_bytes()), original)
        # Explicit overwrite still permits deliberate replay of sparse input.
        self.assertEqual(self.build(overwrite=True).built_days, 1)
        self.assertEqual(self.action(), "skip_existing")

    def test_repair_preserves_previously_used_lookahead_even_in_trailing_mode(self) -> None:
        original = self.book.read_bytes(), self.audit.read_bytes()
        self.ckpt.write_bytes(b"broken")
        raw = next(self.cfg.input_dir.rglob(f"date={self.following}/hour=00/BTCUSDT.parquet"))
        raw.rename(raw.with_suffix(".saved"))
        self.assertEqual(self.build().failed_days, 1)
        self.assertEqual((self.book.read_bytes(), self.audit.read_bytes()), original)
        raw.with_suffix(".saved").rename(raw)
        self.assertEqual(self.build().built_days, 1)
        self.assertEqual(self.action(), "skip_existing")

    def test_lost_lookahead_after_planning_never_publishes_a_day(self) -> None:
        self.add_second_hour()
        original = self.audit.read_bytes()
        missing = self.cfg.input_dir / "vanished.parquet"
        for workers in (1, 2):
            with (
                self.subTest(workers=workers),
                patch.object(builder_module, "find_next_day_h00", return_value=(missing, False)),
            ):
                with self.assertLogs(builder_module.logger, level="ERROR"):
                    result = self.build(
                        overwrite=True, allow_trailing_day=False, prefetch_workers=workers
                    )
                self.assertEqual(result.failed_days, 1)
                self.assertEqual(self.audit.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
