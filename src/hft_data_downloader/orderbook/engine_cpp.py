"""On-demand C++17 native accelerator wrapper (ctypes) and engine factory."""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional, Union

import numpy as np

from .config import INT64_NULL, OrderbookBuildConfig
from .engine_py import (
    GridBatchResult,
    PythonOrderbookEngine,
    allocate_grid_buffers,
    slice_grid_result,
)
from .reader import RawOrderbookChunk
from .state import BookCheckpoint, EngineChunkMetrics

logger = logging.getLogger(__name__)

_REANCHOR_MODE_MAP = {
    "always": 0,
    "on_gap": 1,
    "never": 2,
}

_CPP_SOURCE_PATH = Path(__file__).resolve().parent / "_native" / "book_engine.cpp"
_LOADED_LIB: Optional[ctypes.CDLL] = None


class _ChunkMetricsC(ctypes.Structure):
    _fields_ = [
        ("raw_rows", ctypes.c_int64),
        ("update_events", ctypes.c_int64),
        ("duplicate_or_stale_events", ctypes.c_int64),
        ("snapshots_seen", ctypes.c_int64),
        ("snapshots_applied", ctypes.c_int64),
        ("noop_events", ctypes.c_int64),
        ("soft_gaps", ctypes.c_int64),
        ("hard_resets", ctypes.c_int64),
        ("crossed_pruned_levels", ctypes.c_int64),
        ("emitted_rows", ctypes.c_int64),
    ]


class _EngineStateMetaC(ctypes.Structure):
    _fields_ = [
        ("has_state", ctypes.c_int8),
        ("base_status", ctypes.c_int8),
        ("last_applied_u", ctypes.c_int64),
        ("last_event_time", ctypes.c_int64),
        ("last_received_time", ctypes.c_int64),
        ("last_gap_ts_ms", ctypes.c_int64),
        ("recovery_start_ts_ms", ctypes.c_int64),
        ("num_bids", ctypes.c_int64),
        ("num_asks", ctypes.c_int64),
    ]


def _native_cache_dir() -> Path:
    env_dir = os.environ.get("HFT_BOOK_NATIVE_CACHE")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    candidates = [
        Path.home() / ".cache" / "hft_data_downloader" / "native",
        Path(tempfile.gettempdir()) / "hft_data_downloader_native",
    ]
    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            probe = cand / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return cand
        except OSError:
            continue
    return Path(tempfile.gettempdir())


def _find_cpp_compiler() -> Optional[str]:
    for candidate in ("c++", "g++", "clang++"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


def _shared_lib_suffix() -> str:
    if sys.platform == "darwin":
        return ".dylib"
    if sys.platform == "win32":
        return ".dll"
    return ".so"


def compile_or_load_native_lib() -> ctypes.CDLL:
    """Compile ``book_engine.cpp`` once (cached by SHA-256 + platform) and return loaded CDLL."""
    global _LOADED_LIB
    if _LOADED_LIB is not None:
        return _LOADED_LIB

    if not _CPP_SOURCE_PATH.is_file():
        raise RuntimeError(f"Native C++ source not found: {_CPP_SOURCE_PATH}")

    compiler = _find_cpp_compiler()
    if compiler is None:
        raise RuntimeError("No C++17 compiler (c++/g++/clang++) found in PATH.")

    src_bytes = _CPP_SOURCE_PATH.read_bytes()
    digest = hashlib.sha256(src_bytes).hexdigest()[:16]
    arch = f"{sys.platform}_{platform.machine()}"
    cache_dir = _native_cache_dir()
    lib_path = cache_dir / f"libhft_book_engine_{arch}_{digest}{_shared_lib_suffix()}"

    if not lib_path.is_file():
        tmp_lib = cache_dir / f".tmp_{os.getpid()}_{lib_path.name}"
        cmd = [
            compiler,
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            str(_CPP_SOURCE_PATH),
            "-o",
            str(tmp_lib),
        ]
        logger.info("Compiling native C++17 orderbook engine -> %s", lib_path)
        proc = subprocess.run(cmd, text=True, capture_output=True)
        if proc.returncode != 0:
            tmp_lib.unlink(missing_ok=True)
            raise RuntimeError(
                f"Failed to compile C++17 orderbook engine ({compiler}):\n"
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )
        os.replace(tmp_lib, lib_path)

    lib = ctypes.CDLL(str(lib_path))
    _configure_lib_signatures(lib)
    _LOADED_LIB = lib
    return lib


def _configure_lib_signatures(lib: ctypes.CDLL) -> None:
    i64_p = ctypes.POINTER(ctypes.c_int64)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    i8_p = ctypes.POINTER(ctypes.c_int8)
    f32_p = ctypes.POINTER(ctypes.c_float)
    f64_p = ctypes.POINTER(ctypes.c_double)

    lib.book_create.argtypes = [
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int64,
    ]
    lib.book_create.restype = ctypes.c_void_p

    lib.book_destroy.argtypes = [ctypes.c_void_p]
    lib.book_destroy.restype = None

    lib.book_load_state.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_EngineStateMetaC),
        i64_p,
        f64_p,
        i64_p,
        ctypes.c_int64,
        i64_p,
        f64_p,
        i64_p,
        ctypes.c_int64,
    ]
    lib.book_load_state.restype = None

    lib.book_get_state_meta.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_EngineStateMetaC),
    ]
    lib.book_get_state_meta.restype = None

    lib.book_export_levels.argtypes = [
        ctypes.c_void_p,
        i64_p,
        f64_p,
        i64_p,
        i64_p,
        f64_p,
        i64_p,
    ]
    lib.book_export_levels.restype = None

    lib.book_process_chunk.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        i64_p,
        i64_p,
        u8_p,
        i64_p,
        i64_p,
        i64_p,
        i64_p,
        u8_p,
        i64_p,
        f64_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        i64_p,
        i64_p,
        i64_p,
        i64_p,
        i8_p,
        f32_p,
        f64_p,
        f64_p,
        f64_p,
        f64_p,
        i64_p,
        ctypes.POINTER(_ChunkMetricsC),
    ]
    lib.book_process_chunk.restype = ctypes.c_int64

    lib.book_flush_grid_until.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        i64_p,
        i64_p,
        i64_p,
        i64_p,
        i8_p,
        f32_p,
        f64_p,
        f64_p,
        f64_p,
        f64_p,
        i64_p,
        ctypes.POINTER(_ChunkMetricsC),
    ]
    lib.book_flush_grid_until.restype = ctypes.c_int64


def _ptr_i64(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_int64):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


def _ptr_u8(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_uint8):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def _ptr_i8(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_int8):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))


def _ptr_f32(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_float):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _ptr_f64(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_double):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _metrics_from_c(cm: _ChunkMetricsC) -> EngineChunkMetrics:
    return EngineChunkMetrics(
        raw_rows=int(cm.raw_rows),
        update_events=int(cm.update_events),
        duplicate_or_stale_events=int(cm.duplicate_or_stale_events),
        snapshots_seen=int(cm.snapshots_seen),
        snapshots_applied=int(cm.snapshots_applied),
        noop_events=int(cm.noop_events),
        soft_gaps=int(cm.soft_gaps),
        hard_resets=int(cm.hard_resets),
        crossed_pruned_levels=int(cm.crossed_pruned_levels),
        emitted_rows=int(cm.emitted_rows),
    )


class CppOrderbookEngine:
    """Zero-copy ctypes wrapper around the C++17 ``BookEngine`` shared library."""

    engine_name: str = "cpp"

    def __init__(self, config: OrderbookBuildConfig) -> None:
        self.config = config
        self._lib = compile_or_load_native_lib()
        self._handle = self._lib.book_create(
            int(config.depth),
            int(config.freq_ms),
            int(config.soft_gap_ms),
            int(config.soft_recovery_ms),
            int(config.warmup_ms),
            int(config.stale_ms),
            int(config.max_book_levels),
            int(_REANCHOR_MODE_MAP[config.reanchor_mode]),
            int(config.price_scale),
        )
        if not self._handle:
            raise RuntimeError("Failed to allocate native C++17 BookEngine instance.")

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            self._lib.book_destroy(handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "CppOrderbookEngine":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def load_checkpoint(self, checkpoint: BookCheckpoint) -> None:
        if checkpoint.price_scale != self.config.price_scale:
            raise ValueError(
                f"Checkpoint price_scale ({checkpoint.price_scale}) != "
                f"engine price_scale ({self.config.price_scale})"
            )
        bt = np.ascontiguousarray(checkpoint.bids_ticks, dtype=np.int64)
        bq = np.ascontiguousarray(checkpoint.bids_qty, dtype=np.float64)
        bu = np.ascontiguousarray(checkpoint.bids_last_u, dtype=np.int64)
        at = np.ascontiguousarray(checkpoint.asks_ticks, dtype=np.int64)
        aq = np.ascontiguousarray(checkpoint.asks_qty, dtype=np.float64)
        au = np.ascontiguousarray(checkpoint.asks_last_u, dtype=np.int64)

        meta = _EngineStateMetaC(
            has_state=1 if checkpoint.has_state else 0,
            base_status=int(checkpoint.base_status),
            last_applied_u=int(checkpoint.last_applied_u),
            last_event_time=int(checkpoint.last_event_time),
            last_received_time=int(checkpoint.last_received_time),
            last_gap_ts_ms=int(checkpoint.last_gap_ts_ms),
            recovery_start_ts_ms=int(checkpoint.recovery_start_ts_ms),
            num_bids=len(bt),
            num_asks=len(at),
        )
        self._lib.book_load_state(
            self._handle,
            ctypes.byref(meta),
            _ptr_i64(bt),
            _ptr_f64(bq),
            _ptr_i64(bu),
            len(bt),
            _ptr_i64(at),
            _ptr_f64(aq),
            _ptr_i64(au),
            len(at),
        )

    def export_checkpoint(self, exchange: str, symbol: str, date_str: str) -> BookCheckpoint:
        meta = _EngineStateMetaC()
        self._lib.book_get_state_meta(self._handle, ctypes.byref(meta))

        n_b = int(meta.num_bids)
        n_a = int(meta.num_asks)
        bt = np.empty(n_b, dtype=np.int64)
        bq = np.empty(n_b, dtype=np.float64)
        bu = np.empty(n_b, dtype=np.int64)
        at = np.empty(n_a, dtype=np.int64)
        aq = np.empty(n_a, dtype=np.float64)
        au = np.empty(n_a, dtype=np.int64)

        self._lib.book_export_levels(
            self._handle,
            _ptr_i64(bt),
            _ptr_f64(bq),
            _ptr_i64(bu),
            _ptr_i64(at),
            _ptr_f64(aq),
            _ptr_i64(au),
        )
        return BookCheckpoint(
            exchange=exchange,
            symbol=symbol,
            date=date_str,
            price_scale=self.config.price_scale,
            has_state=bool(meta.has_state),
            last_applied_u=int(meta.last_applied_u),
            last_event_time=int(meta.last_event_time),
            last_received_time=int(meta.last_received_time),
            base_status=int(meta.base_status),
            last_gap_ts_ms=int(meta.last_gap_ts_ms),
            recovery_start_ts_ms=int(meta.recovery_start_ts_ms),
            bids_ticks=bt,
            bids_qty=bq,
            bids_last_u=bu,
            asks_ticks=at,
            asks_qty=aq,
            asks_last_u=au,
        )

    def process_chunk(
        self,
        chunk: RawOrderbookChunk,
        *,
        next_grid_ms: int,
        grid_end_ms: int,
        event_cutoff_ms: Optional[int] = None,
    ) -> GridBatchResult:
        if grid_end_ms <= next_grid_ms:
            capacity = 0
        else:
            capacity = (grid_end_ms - next_grid_ms + self.config.freq_ms - 1) // self.config.freq_ms

        buffers = allocate_grid_buffers(capacity, self.config.depth)
        (
            timestamp_ms,
            last_event_time,
            last_received_time,
            final_update_id,
            book_status,
            seconds_since_gap,
            bid_prices,
            bid_qtys,
            ask_prices,
            ask_qtys,
        ) = buffers

        out_next_grid = ctypes.c_int64(next_grid_ms)
        c_metrics = _ChunkMetricsC()
        cutoff = int(event_cutoff_ms) if event_cutoff_ms is not None else INT64_NULL

        rx = np.ascontiguousarray(chunk.received_time, dtype=np.int64)
        et = np.ascontiguousarray(chunk.event_time, dtype=np.int64)
        etype = np.ascontiguousarray(chunk.event_type, dtype=np.uint8)
        fu = np.ascontiguousarray(chunk.first_update_id, dtype=np.int64)
        u = np.ascontiguousarray(chunk.final_update_id, dtype=np.int64)
        pu = np.ascontiguousarray(chunk.prev_final_update_id, dtype=np.int64)
        lu = np.ascontiguousarray(chunk.last_update_id, dtype=np.int64)
        side = np.ascontiguousarray(chunk.side, dtype=np.uint8)
        ticks = np.ascontiguousarray(chunk.price_ticks, dtype=np.int64)
        qty = np.ascontiguousarray(chunk.quantity, dtype=np.float64)

        count = int(
            self._lib.book_process_chunk(
                self._handle,
                int(chunk.num_rows),
                _ptr_i64(rx),
                _ptr_i64(et),
                _ptr_u8(etype),
                _ptr_i64(fu),
                _ptr_i64(u),
                _ptr_i64(pu),
                _ptr_i64(lu),
                _ptr_u8(side),
                _ptr_i64(ticks),
                _ptr_f64(qty),
                int(next_grid_ms),
                int(grid_end_ms),
                cutoff,
                int(capacity),
                _ptr_i64(timestamp_ms),
                _ptr_i64(last_event_time),
                _ptr_i64(last_received_time),
                _ptr_i64(final_update_id),
                _ptr_i8(book_status),
                _ptr_f32(seconds_since_gap),
                _ptr_f64(bid_prices),
                _ptr_f64(bid_qtys),
                _ptr_f64(ask_prices),
                _ptr_f64(ask_qtys),
                ctypes.byref(out_next_grid),
                ctypes.byref(c_metrics),
            )
        )
        return slice_grid_result(buffers, count, int(out_next_grid.value), _metrics_from_c(c_metrics))

    def flush_grid_until(
        self,
        *,
        next_grid_ms: int,
        grid_end_ms: int,
    ) -> GridBatchResult:
        if grid_end_ms <= next_grid_ms:
            buffers = allocate_grid_buffers(0, self.config.depth)
            return slice_grid_result(buffers, 0, next_grid_ms, EngineChunkMetrics())

        capacity = (grid_end_ms - next_grid_ms + self.config.freq_ms - 1) // self.config.freq_ms
        buffers = allocate_grid_buffers(capacity, self.config.depth)
        (
            timestamp_ms,
            last_event_time,
            last_received_time,
            final_update_id,
            book_status,
            seconds_since_gap,
            bid_prices,
            bid_qtys,
            ask_prices,
            ask_qtys,
        ) = buffers

        out_next_grid = ctypes.c_int64(next_grid_ms)
        c_metrics = _ChunkMetricsC()
        count = int(
            self._lib.book_flush_grid_until(
                self._handle,
                int(next_grid_ms),
                int(grid_end_ms),
                int(capacity),
                _ptr_i64(timestamp_ms),
                _ptr_i64(last_event_time),
                _ptr_i64(last_received_time),
                _ptr_i64(final_update_id),
                _ptr_i8(book_status),
                _ptr_f32(seconds_since_gap),
                _ptr_f64(bid_prices),
                _ptr_f64(bid_qtys),
                _ptr_f64(ask_prices),
                _ptr_f64(ask_qtys),
                ctypes.byref(out_next_grid),
                ctypes.byref(c_metrics),
            )
        )
        return slice_grid_result(buffers, count, int(out_next_grid.value), _metrics_from_c(c_metrics))


OrderbookEngine = Union[CppOrderbookEngine, PythonOrderbookEngine]


def create_engine(config: OrderbookBuildConfig) -> OrderbookEngine:
    """Create the requested replay engine (auto prefers C++17 with transparent Python fallback)."""
    if config.engine == "python":
        return PythonOrderbookEngine(config)
    if config.engine == "cpp":
        return CppOrderbookEngine(config)
    try:
        return CppOrderbookEngine(config)
    except Exception as exc:
        logger.warning(
            "Native C++17 orderbook engine unavailable (%s); falling back to pure-Python engine.",
            exc,
        )
        return PythonOrderbookEngine(config)
