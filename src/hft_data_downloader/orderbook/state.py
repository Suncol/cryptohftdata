"""Orderbook state checkpoints and per-day audit metadata persistence."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .config import INT64_NULL, PRICE_SCALE, BookStatus

CHECKPOINT_FORMAT_VERSION = 1


@dataclass
class BookCheckpoint:
    """Exact end-of-day state snapshot allowing bit-for-bit resumable replay."""

    exchange: str
    symbol: str
    date: str
    price_scale: int = PRICE_SCALE
    has_state: bool = False
    last_applied_u: int = INT64_NULL
    last_event_time: int = INT64_NULL
    last_received_time: int = INT64_NULL
    base_status: int = int(BookStatus.WARMING_UP)
    last_gap_ts_ms: int = INT64_NULL
    recovery_start_ts_ms: int = INT64_NULL
    bids_ticks: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    bids_qty: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    bids_last_u: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    asks_ticks: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    asks_qty: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    asks_last_u: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    version: int = CHECKPOINT_FORMAT_VERSION

    @property
    def num_bids(self) -> int:
        return int(len(self.bids_ticks))

    @property
    def num_asks(self) -> int:
        return int(len(self.asks_ticks))


def save_checkpoint(checkpoint: BookCheckpoint, path: Path | str) -> Path:
    """Atomically write ``checkpoint`` to ``path`` as a compressed ``.npz`` archive."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(dest.name + ".tmp")

    meta = {
        "version": int(checkpoint.version),
        "exchange": checkpoint.exchange,
        "symbol": checkpoint.symbol,
        "date": checkpoint.date,
        "price_scale": int(checkpoint.price_scale),
        "has_state": bool(checkpoint.has_state),
        "last_applied_u": int(checkpoint.last_applied_u),
        "last_event_time": int(checkpoint.last_event_time),
        "last_received_time": int(checkpoint.last_received_time),
        "base_status": int(checkpoint.base_status),
        "last_gap_ts_ms": int(checkpoint.last_gap_ts_ms),
        "recovery_start_ts_ms": int(checkpoint.recovery_start_ts_ms),
    }
    meta_bytes = np.frombuffer(json.dumps(meta, sort_keys=True).encode("utf-8"), dtype=np.uint8)

    try:
        with open(tmp_path, "wb") as fh:
            np.savez_compressed(
                fh,
                meta_json=meta_bytes,
                bids_ticks=np.ascontiguousarray(checkpoint.bids_ticks, dtype=np.int64),
                bids_qty=np.ascontiguousarray(checkpoint.bids_qty, dtype=np.float64),
                bids_last_u=np.ascontiguousarray(checkpoint.bids_last_u, dtype=np.int64),
                asks_ticks=np.ascontiguousarray(checkpoint.asks_ticks, dtype=np.int64),
                asks_qty=np.ascontiguousarray(checkpoint.asks_qty, dtype=np.float64),
                asks_last_u=np.ascontiguousarray(checkpoint.asks_last_u, dtype=np.int64),
            )
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest)
        return dest
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def load_checkpoint(path: Path | str) -> BookCheckpoint:
    """Load a previously persisted ``BookCheckpoint`` from ``.ckpt.npz``."""
    src = Path(path)
    with np.load(src, allow_pickle=False) as data:
        meta = json.loads(bytes(data["meta_json"]).decode("utf-8"))
        version = int(meta.get("version", 1))
        if version != CHECKPOINT_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported checkpoint version {version} in {src} "
                f"(expected {CHECKPOINT_FORMAT_VERSION})"
            )
        return BookCheckpoint(
            version=version,
            exchange=str(meta["exchange"]),
            symbol=str(meta["symbol"]),
            date=str(meta["date"]),
            price_scale=int(meta["price_scale"]),
            has_state=bool(meta["has_state"]),
            last_applied_u=int(meta["last_applied_u"]),
            last_event_time=int(meta["last_event_time"]),
            last_received_time=int(meta["last_received_time"]),
            base_status=int(meta["base_status"]),
            last_gap_ts_ms=int(meta["last_gap_ts_ms"]),
            recovery_start_ts_ms=int(meta["recovery_start_ts_ms"]),
            bids_ticks=np.ascontiguousarray(data["bids_ticks"], dtype=np.int64),
            bids_qty=np.ascontiguousarray(data["bids_qty"], dtype=np.float64),
            bids_last_u=np.ascontiguousarray(data["bids_last_u"], dtype=np.int64),
            asks_ticks=np.ascontiguousarray(data["asks_ticks"], dtype=np.int64),
            asks_qty=np.ascontiguousarray(data["asks_qty"], dtype=np.float64),
            asks_last_u=np.ascontiguousarray(data["asks_last_u"], dtype=np.int64),
        )


@dataclass
class EngineChunkMetrics:
    """Counters accumulated while replaying one input chunk."""

    raw_rows: int = 0
    update_events: int = 0
    duplicate_or_stale_events: int = 0
    snapshots_seen: int = 0
    snapshots_applied: int = 0
    noop_events: int = 0
    soft_gaps: int = 0
    hard_resets: int = 0
    crossed_pruned_levels: int = 0
    emitted_rows: int = 0

    def merge_inplace(self, other: "EngineChunkMetrics") -> None:
        self.raw_rows += other.raw_rows
        self.update_events += other.update_events
        self.duplicate_or_stale_events += other.duplicate_or_stale_events
        self.snapshots_seen += other.snapshots_seen
        self.snapshots_applied += other.snapshots_applied
        self.noop_events += other.noop_events
        self.soft_gaps += other.soft_gaps
        self.hard_resets += other.hard_resets
        self.crossed_pruned_levels += other.crossed_pruned_levels
        self.emitted_rows += other.emitted_rows


@dataclass
class DayAuditStats:
    """Full audit summary persisted per symbol-day alongside output Parquet."""

    exchange: str
    symbol: str
    date: str
    depth: int
    freq_ms: int
    engine_used: str
    status: str  # "ok", "skipped", "failed"
    input_hours_found: int = 0
    missing_hours: list[int] = field(default_factory=list)
    used_prev_checkpoint: bool = False
    used_next_day_spillover: bool = False
    raw_rows: int = 0
    update_events: int = 0
    duplicate_or_stale_events: int = 0
    snapshots_seen: int = 0
    snapshots_applied: int = 0
    noop_events: int = 0
    soft_gaps: int = 0
    hard_resets: int = 0
    crossed_pruned_levels: int = 0
    emitted_rows: int = 0
    status_counts: dict[str, int] = field(default_factory=dict)
    crossed_output_rows: int = 0
    end_bids_depth: int = 0
    end_asks_depth: int = 0
    end_book_status: int = int(BookStatus.WARMING_UP)
    output_path: Optional[str] = None
    output_bytes: int = 0
    checkpoint_path: Optional[str] = None
    elapsed_seconds: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def save_audit_json(stats: DayAuditStats, path: Path | str) -> Path:
    """Atomically write ``stats`` to ``path`` as formatted UTF-8 JSON."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(dest.name + ".tmp")
    try:
        tmp_path.write_text(
            json.dumps(stats.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, dest)
        return dest
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
