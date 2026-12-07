"""Fast, schema-evolution-tolerant PyArrow reader for CryptoHFTData orderbook Parquet files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .config import (
    EVENT_SNAPSHOT,
    EVENT_UPDATE,
    INT64_NULL,
    PRICE_SCALE,
    SIDE_ASK,
    SIDE_BID,
    SIDE_NOOP,
)

_REQUIRED_COLUMNS = (
    "received_time",
    "event_time",
    "event_type",
    "final_update_id",
    "side",
    "price",
    "quantity",
)
_OPTIONAL_COLUMNS = (
    "first_update_id",
    "prev_final_update_id",
    "last_update_id",
)


@dataclass
class RawOrderbookChunk:
    """Zero-copy contiguous NumPy columns extracted from a raw hourly Parquet file."""

    received_time: np.ndarray  # int64 (ns)
    event_time: np.ndarray  # int64 (ms)
    event_type: np.ndarray  # uint8 (0=update, 1=snapshot)
    first_update_id: np.ndarray  # int64 (INT64_NULL if missing)
    final_update_id: np.ndarray  # int64 (INT64_NULL if missing)
    prev_final_update_id: np.ndarray  # int64 (INT64_NULL if missing)
    last_update_id: np.ndarray  # int64 (INT64_NULL if missing)
    side: np.ndarray  # uint8 (0=bid, 1=ask, 2=noop)
    price_ticks: np.ndarray  # int64 (round(price * price_scale))
    quantity: np.ndarray  # float64

    @property
    def num_rows(self) -> int:
        return int(len(self.event_time))

    @classmethod
    def empty(cls) -> "RawOrderbookChunk":
        return cls(
            received_time=np.empty(0, dtype=np.int64),
            event_time=np.empty(0, dtype=np.int64),
            event_type=np.empty(0, dtype=np.uint8),
            first_update_id=np.empty(0, dtype=np.int64),
            final_update_id=np.empty(0, dtype=np.int64),
            prev_final_update_id=np.empty(0, dtype=np.int64),
            last_update_id=np.empty(0, dtype=np.int64),
            side=np.empty(0, dtype=np.uint8),
            price_ticks=np.empty(0, dtype=np.int64),
            quantity=np.empty(0, dtype=np.float64),
        )


def _col_to_int64_array(
    table: pa.Table,
    name: str,
    n_rows: int,
    *,
    fill_value: int = INT64_NULL,
) -> np.ndarray:
    if name not in table.schema.names:
        return np.full(n_rows, fill_value, dtype=np.int64)
    col = table.column(name)
    if pa.types.is_null(col.type):
        return np.full(n_rows, fill_value, dtype=np.int64)
    if not pa.types.is_int64(col.type):
        col = pc.cast(col, pa.int64())
    filled = pc.fill_null(col, pa.scalar(fill_value, type=pa.int64()))
    return np.ascontiguousarray(filled.to_numpy(zero_copy_only=False), dtype=np.int64)


def _col_to_float64_array(table: pa.Table, name: str) -> np.ndarray:
    col = table.column(name)
    if pa.types.is_null(col.type):
        return np.zeros(table.num_rows, dtype=np.float64)
    if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
        # Empty strings on noop rows cannot cast to float64 directly -> convert "" to null first.
        is_empty = pc.equal(col, "")
        col = pc.if_else(is_empty, pa.scalar(None, type=col.type), col)
    if not pa.types.is_float64(col.type):
        col = pc.cast(col, pa.float64())
    filled = pc.fill_null(col, pa.scalar(0.0, type=pa.float64()))
    arr = np.ascontiguousarray(filled.to_numpy(zero_copy_only=False), dtype=np.float64)
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def _encode_event_type(col: pa.ChunkedArray) -> np.ndarray:
    lower = pc.utf8_lower(col)
    is_snap = pc.fill_null(pc.equal(lower, "snapshot"), False)
    arr = is_snap.to_numpy(zero_copy_only=False)
    out = np.full(len(arr), EVENT_UPDATE, dtype=np.uint8)
    out[arr] = EVENT_SNAPSHOT
    return out


def _encode_side(col: pa.ChunkedArray) -> np.ndarray:
    lower = pc.utf8_lower(col)
    is_bid = pc.fill_null(pc.equal(lower, "bid"), False).to_numpy(zero_copy_only=False)
    is_ask = pc.fill_null(pc.equal(lower, "ask"), False).to_numpy(zero_copy_only=False)
    out = np.full(len(is_bid), SIDE_NOOP, dtype=np.uint8)
    out[is_bid] = SIDE_BID
    out[is_ask] = SIDE_ASK
    return out


def table_to_raw_chunk(
    table: pa.Table,
    *,
    price_scale: int = PRICE_SCALE,
) -> RawOrderbookChunk:
    """Convert an in-memory PyArrow table matching CryptoHFTData schema into contiguous arrays."""
    n = table.num_rows
    if n == 0:
        return RawOrderbookChunk.empty()

    missing_req = [c for c in _REQUIRED_COLUMNS if c not in table.schema.names]
    if missing_req:
        raise ValueError(f"Orderbook Parquet missing required column(s): {missing_req}")

    received_time = _col_to_int64_array(table, "received_time", n)
    event_time = _col_to_int64_array(table, "event_time", n)
    first_update_id = _col_to_int64_array(table, "first_update_id", n)
    final_update_id = _col_to_int64_array(table, "final_update_id", n)
    prev_final_update_id = _col_to_int64_array(table, "prev_final_update_id", n)
    last_update_id = _col_to_int64_array(table, "last_update_id", n)

    event_type = _encode_event_type(table.column("event_type"))
    side = _encode_side(table.column("side"))

    price_f64 = _col_to_float64_array(table, "price")
    quantity = _col_to_float64_array(table, "quantity")
    price_ticks = np.ascontiguousarray(
        np.rint(price_f64 * float(price_scale)), dtype=np.int64
    )

    return RawOrderbookChunk(
        received_time=received_time,
        event_time=event_time,
        event_type=event_type,
        first_update_id=first_update_id,
        final_update_id=final_update_id,
        prev_final_update_id=prev_final_update_id,
        last_update_id=last_update_id,
        side=side,
        price_ticks=price_ticks,
        quantity=quantity,
    )


def _select_available_columns(schema: pa.Schema) -> list[str]:
    names = set(schema.names)
    missing = [c for c in _REQUIRED_COLUMNS if c not in names]
    if missing:
        raise ValueError(f"Orderbook Parquet missing required column(s): {missing}")
    selected = list(_REQUIRED_COLUMNS)
    for opt in _OPTIONAL_COLUMNS:
        if opt in names:
            selected.append(opt)
    return selected


def read_hourly_orderbook_chunk(
    path: Path | str,
    *,
    price_scale: int = PRICE_SCALE,
) -> RawOrderbookChunk:
    """Read one hourly CryptoHFTData orderbook Parquet file into contiguous NumPy arrays."""
    pf = pq.ParquetFile(path)
    if pf.metadata is not None and pf.metadata.num_rows == 0:
        return RawOrderbookChunk.empty()
    cols = _select_available_columns(pf.schema_arrow)
    table = pf.read(columns=cols)
    return table_to_raw_chunk(table, price_scale=price_scale)


def read_spillover_chunk(
    next_day_h00_path: Path | str,
    cutoff_event_time_ms: int,
    *,
    price_scale: int = PRICE_SCALE,
    safety_margin_ms: int = 5_000,
) -> RawOrderbookChunk:
    """Read only boundary spillover rows with ``event_time < cutoff_event_time_ms`` from ``(D+1)/hour=00``.

    Because CryptoHFTData partitions hourly files by collector ``received_time`` (which lags
    exchange ``event_time`` by ~100-200ms), the final 1-2 frames of UTC day ``D`` live at the
    start of ``(D+1)/hour=00``. Reading row-group-by-row-group stops immediately once
    ``min(event_time) >= cutoff_event_time_ms + safety_margin_ms``, typically touching only
    the first row group.
    """
    pf = pq.ParquetFile(next_day_h00_path)
    if pf.metadata is None or pf.metadata.num_rows == 0:
        return RawOrderbookChunk.empty()

    cols = _select_available_columns(pf.schema_arrow)
    filtered_tables: list[pa.Table] = []

    for rg_idx in range(pf.num_row_groups):
        rg_table = pf.read_row_group(rg_idx, columns=cols)
        if rg_table.num_rows == 0:
            continue
        et_col = rg_table.column("event_time")
        min_et = pc.min(et_col).as_py()
        if min_et is not None and min_et >= cutoff_event_time_ms + safety_margin_ms:
            break
        mask = pc.less(et_col, pa.scalar(cutoff_event_time_ms, type=et_col.type))
        sub = rg_table.filter(mask)
        if sub.num_rows > 0:
            filtered_tables.append(sub)
        max_et = pc.max(et_col).as_py()
        if max_et is not None and max_et >= cutoff_event_time_ms + safety_margin_ms:
            break

    if not filtered_tables:
        return RawOrderbookChunk.empty()
    combined = (
        filtered_tables[0]
        if len(filtered_tables) == 1
        else pa.concat_tables(filtered_tables)
    )
    return table_to_raw_chunk(combined, price_scale=price_scale)
