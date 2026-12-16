"""Orderbook state checkpoints and per-day audit metadata persistence."""

from __future__ import annotations

import io
import json
import os
import zipfile
import zlib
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
    return decode_checkpoint(src.read_bytes(), src)


def decode_checkpoint(payload: bytes, src: Path) -> BookCheckpoint:
    """Validate the exact bytes checked by resume before passing arrays to either engine."""
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            checkpoint = _unpack_checkpoint(data, src)
    except (
        KeyError,
        AttributeError,
        TypeError,
        ValueError,
        OSError,
        EOFError,
        OverflowError,
        zipfile.BadZipFile,
        zlib.error,
    ) as exc:
        raise ValueError(f"Invalid checkpoint {src}: {exc}") from exc
    return checkpoint


def _unpack_checkpoint(data: np.lib.npyio.NpzFile, src: Path) -> BookCheckpoint:
    # Native replay takes one count per side, shared by three raw pointers.
    levels = {}
    for side in ("bids", "asks"):
        for field_name, dtype in (("ticks", np.int64), ("qty", np.float64), ("last_u", np.int64)):
            key = f"{side}_{field_name}"
            values = data[key]
            if values.ndim != 1 or values.dtype != dtype:
                raise ValueError(f"Invalid {key} shape or dtype")
            levels[key] = np.ascontiguousarray(values)
        ticks, qty, last_u = (levels[f"{side}_{k}"] for k in ("ticks", "qty", "last_u"))
        if not (len(ticks) == len(qty) == len(last_u)):
            raise ValueError(f"Inconsistent {side} array lengths")
        if not np.isfinite(qty).all() or np.any(qty <= 0):
            raise ValueError(f"Invalid {side} quantities")

    meta = json.loads(bytes(data["meta_json"]).decode("utf-8"))
    version = meta["version"]
    if version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint version {version} in {src} "
            f"(expected {CHECKPOINT_FORMAT_VERSION})"
        )
    if not isinstance(meta["has_state"], bool):
        raise ValueError("Invalid has_state")
    for key in (
        "price_scale",
        "base_status",
        "last_applied_u",
        "last_event_time",
        "last_received_time",
        "last_gap_ts_ms",
        "recovery_start_ts_ms",
    ):
        if type(meta[key]) is not int or not INT64_NULL <= meta[key] < 2**63:
            raise ValueError(f"Invalid {key}")
    BookStatus(meta["base_status"])
    return BookCheckpoint(**meta, **levels)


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
    output_mtime_ns: Optional[int] = None
    checkpoint_sha256: Optional[str] = None
    prev_checkpoint_sha256: Optional[str] = None
    replay_config: Optional[dict[str, int | str]] = None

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
