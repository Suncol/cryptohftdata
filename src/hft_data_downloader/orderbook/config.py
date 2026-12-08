"""Configuration, output Arrow schema, status codes, and canonical path helpers."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from enum import IntEnum
from pathlib import Path
from typing import Literal, Optional
from urllib.parse import quote

import pyarrow as pa

#: Fixed-point price multiplier (1e8) used to key internal orderbook levels as int64.
#: Supports prices up to ~90,000,000 with 8 decimal places without float64 precision loss.
PRICE_SCALE: int = 100_000_000

#: Sentinel value representing NULL for int64 arrays crossing Python <-> C++ boundaries.
INT64_NULL: int = -(1 << 63)

#: Side numeric encodings shared between reader, Python engine, and C++17 engine.
SIDE_BID: int = 0
SIDE_ASK: int = 1
SIDE_NOOP: int = 2

#: Event type numeric encodings shared between reader, Python engine, and C++17 engine.
EVENT_UPDATE: int = 0
EVENT_SNAPSHOT: int = 1

EngineChoice = Literal["auto", "cpp", "python"]
ReanchorMode = Literal["always", "on_gap", "never"]


class BookStatus(IntEnum):
    """Per-row quality status code emitted on every sampled grid timestamp."""

    #: Anchored by a REST snapshot with an unbroken sequence chain ever since.
    OK_ANCHORED = 0
    #: Continuous delta replay (post-warmup or recovered after a short gap), uncrossed & full depth.
    OK_CONTINUOUS = 1
    #: Short sequence gap (<= soft_gap_ms) occurred; book retained with freshness-based crossed pruning.
    SOFT_GAP_RECOVERING = 2
    #: Cold start without snapshot or hard reset after long gap / missing hour; accumulating depth.
    WARMING_UP = 3
    #: No new exchange update received within stale_ms before this grid timestamp.
    STALE_NO_UPDATE = 4


@dataclass(frozen=True)
class OrderbookBuildConfig:
    """Configuration for reconstructing fixed-depth, fixed-grid full orderbook snapshots."""

    exchange: str = "binance_futures"
    input_dir: Path = Path("data")
    output_dir: Path = Path("data_book_top20_100ms")
    depth: int = 20
    freq_ms: int = 100
    soft_gap_ms: int = 10_000
    soft_recovery_ms: int = 30_000
    warmup_ms: int = 60_000
    stale_ms: int = 5_000
    max_book_levels: int = 2_000
    reanchor_mode: ReanchorMode = "always"
    engine: EngineChoice = "auto"
    compression: str = "zstd"
    compression_level: int = 3
    row_group_size: int = 86_400
    prefetch_workers: int = 1
    min_free_gib: float = 10.0
    overwrite: bool = False
    allow_trailing_day: bool = False
    staging_dir: Optional[Path] = None
    price_scale: int = PRICE_SCALE

    def __post_init__(self) -> None:
        if self.depth < 1:
            raise ValueError(f"depth must be >= 1, got {self.depth}")
        if self.freq_ms < 1:
            raise ValueError(f"freq_ms must be >= 1, got {self.freq_ms}")
        if 86_400_000 % self.freq_ms != 0:
            raise ValueError(
                f"freq_ms ({self.freq_ms}) must evenly divide 86,400,000 ms (1 UTC day)"
            )
        if self.max_book_levels < self.depth:
            raise ValueError(
                f"max_book_levels ({self.max_book_levels}) must be >= depth ({self.depth})"
            )
        if self.soft_gap_ms < 0 or self.soft_recovery_ms < 0 or self.warmup_ms < 0:
            raise ValueError("Gap and warmup durations must be >= 0")
        if self.stale_ms < 0:
            raise ValueError("stale_ms must be >= 0")
        if self.price_scale < 1:
            raise ValueError("price_scale must be >= 1")
        if self.engine not in ("auto", "cpp", "python"):
            raise ValueError(f"Unsupported engine {self.engine!r}")
        if self.reanchor_mode not in ("always", "on_gap", "never"):
            raise ValueError(f"Unsupported reanchor_mode {self.reanchor_mode!r}")
        if self.prefetch_workers < 1:
            raise ValueError(f"prefetch_workers must be >= 1, got {self.prefetch_workers}")

    @property
    def rows_per_day(self) -> int:
        return 86_400_000 // self.freq_ms

    @property
    def resolved_staging_dir(self) -> Path:
        if self.staging_dir is not None:
            return Path(self.staging_dir).expanduser().resolve()
        return Path(tempfile.gettempdir()) / "hft_book_staging"


def build_output_schema(depth: int = 20) -> pa.Schema:
    """Return the deterministic PyArrow schema for a flat wide Top-N orderbook table."""
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")

    fields: list[pa.Field] = [
        pa.field("timestamp_ms", pa.int64(), nullable=False),
        pa.field("last_event_time", pa.int64(), nullable=True),
        pa.field("last_received_time", pa.int64(), nullable=True),
        pa.field("final_update_id", pa.int64(), nullable=True),
        pa.field("book_status", pa.int8(), nullable=False),
        pa.field("seconds_since_gap", pa.float32(), nullable=True),
    ]
    for i in range(depth):
        fields.append(pa.field(f"bid_price_{i}", pa.float64(), nullable=True))
    for i in range(depth):
        fields.append(pa.field(f"bid_qty_{i}", pa.float64(), nullable=True))
    for i in range(depth):
        fields.append(pa.field(f"ask_price_{i}", pa.float64(), nullable=True))
    for i in range(depth):
        fields.append(pa.field(f"ask_qty_{i}", pa.float64(), nullable=True))
    return pa.schema(fields)


def encode_symbol(symbol: str) -> str:
    """Mirror cryptohftdata URL-safe symbol encoding for Hive paths."""
    return quote(symbol.strip(), safe="-.")


def daily_book_filename(depth: int = 20, freq_ms: int = 100) -> str:
    return f"book_top{depth}_{freq_ms}ms.parquet"


def daily_book_path(
    output_dir: Path | str,
    exchange: str,
    symbol: str,
    date_str: str,
    *,
    depth: int = 20,
    freq_ms: int = 100,
) -> Path:
    """Canonical Hive-partitioned output path for one symbol-day Top-N book Parquet."""
    root = Path(output_dir).expanduser().resolve()
    enc_sym = encode_symbol(symbol)
    return (
        root
        / f"exchange={exchange}"
        / f"symbol={enc_sym}"
        / f"date={date_str}"
        / daily_book_filename(depth, freq_ms)
    )


def checkpoint_path(
    output_dir: Path | str,
    exchange: str,
    symbol: str,
    date_str: str,
) -> Path:
    """Canonical path for end-of-day full orderbook state checkpoint (.ckpt.npz)."""
    root = Path(output_dir).expanduser().resolve()
    enc_sym = encode_symbol(symbol)
    return (
        root
        / "_checkpoints"
        / f"exchange={exchange}"
        / f"symbol={enc_sym}"
        / f"date={date_str}.ckpt.npz"
    )


def audit_path(
    output_dir: Path | str,
    exchange: str,
    symbol: str,
    date_str: str,
) -> Path:
    """Canonical path for per-day reconstruction audit summary JSON."""
    root = Path(output_dir).expanduser().resolve()
    enc_sym = encode_symbol(symbol)
    return (
        root
        / "_audit"
        / f"exchange={exchange}"
        / f"symbol={enc_sym}"
        / f"date={date_str}.json"
    )


def utc_day_bounds_ms(date_str: str) -> tuple[int, int]:
    """Return ``(day_start_ms, day_end_ms)`` in UTC epoch milliseconds for ``YYYY-MM-DD``."""
    d = date.fromisoformat(date_str)
    start_dt = datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
    start_ms = int(start_dt.timestamp() * 1000)
    return start_ms, start_ms + 86_400_000


def previous_date_str(date_str: str) -> str:
    return (date.fromisoformat(date_str) - timedelta(days=1)).isoformat()


def next_date_str(date_str: str) -> str:
    return (date.fromisoformat(date_str) + timedelta(days=1)).isoformat()
