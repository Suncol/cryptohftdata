"""Resumable daily orderbook batch builder with cross-day lookahead and DriveFS-safe I/O."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..downloader import DateLike, normalize_date
from .config import (
    BookStatus,
    OrderbookBuildConfig,
    audit_path,
    build_output_schema,
    checkpoint_path,
    daily_book_path,
    encode_symbol,
    next_date_str,
    previous_date_str,
    utc_day_bounds_ms,
)
from .engine_cpp import OrderbookEngine, create_engine
from .engine_py import GridBatchResult
from .reader import RawOrderbookChunk, read_hourly_orderbook_chunk, read_spillover_chunk
from .resume import completed_day, repair_input_error, replay_config
from .state import (
    DayAuditStats,
    EngineChunkMetrics,
    decode_checkpoint,
    save_audit_json,
    save_checkpoint,
)

logger = logging.getLogger(__name__)

_DATE_DIR_RE = re.compile(r"^date=(\d{4}-\d{2}-\d{2})$")


def _format_bytes(size: int) -> str:
    val = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if val < 1024.0 or unit == "TiB":
            return f"{val:.0f} {unit}" if unit == "B" else f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{size} B"


def _free_gib(path: Path) -> float:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return usage.free / float(1024**3)


def _atomic_deliver_file(src_tmp: Path, dest: Path) -> None:
    """Move or copy ``src_tmp`` onto ``dest`` atomically via a same-dir ``.part`` file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(dest.name + ".part")
    try:
        try:
            os.replace(src_tmp, dest)
            return
        except OSError:
            # Cross-filesystem move (e.g. /tmp -> Google Drive FUSE): stream copy then replace.
            with open(src_tmp, "rb") as fin, open(part_path, "wb") as fout:
                shutil.copyfileobj(fin, fout, length=8 * 1024 * 1024)
                fout.flush()
                os.fsync(fout.fileno())
            os.replace(part_path, dest)
    except BaseException:
        part_path.unlink(missing_ok=True)
        raise
    finally:
        src_tmp.unlink(missing_ok=True)


def discover_orderbook_dates(
    input_dir: Path | str,
    exchange: str,
) -> list[str]:
    """Return sorted ``YYYY-MM-DD`` dates present under ``data_type=orderbook``."""
    ob_root = (
        Path(input_dir).expanduser().resolve()
        / f"exchange={exchange}"
        / "data_type=orderbook"
    )
    if not ob_root.is_dir():
        return []
    dates: list[str] = []
    for entry in ob_root.iterdir():
        if not entry.is_dir():
            continue
        m = _DATE_DIR_RE.match(entry.name)
        if m:
            dates.append(m.group(1))
    dates.sort()
    return dates


def find_hourly_orderbook_files(
    input_dir: Path | str,
    exchange: str,
    symbol: str,
    date_str: str,
) -> tuple[dict[int, Path], bool]:
    """Locate available ``hour=00..23`` Parquet files for ``(symbol, date_str)``.

    Uses single-pass ``os.scandir`` calls to minimize FUSE/Google Drive metadata RPCs.
    Returns ``(hour_to_path, has_inflight_parts)``.
    """
    ob_day_dir = (
        Path(input_dir).expanduser().resolve()
        / f"exchange={exchange}"
        / "data_type=orderbook"
        / f"date={date_str}"
    )
    try:
        day_entries = list(os.scandir(ob_day_dir))
    except FileNotFoundError:
        return {}, False

    enc_sym = encode_symbol(symbol)
    target_name = f"{enc_sym}.parquet"
    hour_map: dict[int, Path] = {}
    has_parts = False

    for entry in day_entries:
        name = entry.name
        if not name.startswith("hour=") or len(name) != 7:
            continue
        try:
            hour = int(name[5:])
        except ValueError:
            continue
        if not (0 <= hour <= 23) or not entry.is_dir():
            continue
        # A failed listing of a discovered hour must not look like a genuine gap.
        with os.scandir(entry.path) as h_it:
            for child in h_it:
                cname = child.name
                if cname == target_name:
                    hour_map[hour] = Path(child.path)
                elif cname.endswith(".part") and cname.startswith(enc_sym):
                    has_parts = True

    return hour_map, has_parts


def find_next_day_h00(
    input_dir: Path | str,
    exchange: str,
    symbol: str,
    date_str: str,
) -> tuple[Optional[Path], bool]:
    """Locate ``(date_str + 1)/hour=00/<symbol>.parquet`` and check for in-flight ``.part`` files."""
    next_d = next_date_str(date_str)
    hdir = (
        Path(input_dir).expanduser().resolve()
        / f"exchange={exchange}"
        / "data_type=orderbook"
        / f"date={next_d}"
        / "hour=00"
    )
    enc_sym = encode_symbol(symbol)
    target_name = f"{enc_sym}.parquet"
    found: Optional[Path] = None
    has_parts = False
    try:
        with os.scandir(hdir) as it:
            for child in it:
                cname = child.name
                if cname == target_name:
                    found = Path(child.path)
                elif cname.endswith(".part") and cname.startswith(enc_sym):
                    has_parts = True
    except FileNotFoundError:
        return None, False
    return found, has_parts


@dataclass
class DayPlanEntry:
    """Dry-run / planning status for one ``(symbol, date)``."""

    symbol: str
    date: str
    action: str  # build, skip_existing, defer_inflight, defer_no_next_day, empty, invalid_output
    input_hours: int
    has_next_day_h00: bool
    has_prev_checkpoint: bool
    existing: Optional[DayAuditStats] = field(default=None, repr=False, compare=False)
    error: Optional[str] = None


@dataclass
class BatchBuildResult:
    """Aggregated outcome of a multi-symbol, multi-day orderbook build run."""

    exchange: str
    depth: int
    freq_ms: int
    engine_used: str
    results: list[DayAuditStats] = field(default_factory=list)
    deferred: list[DayPlanEntry] = field(default_factory=list)
    stopped_low_disk: bool = False
    elapsed_seconds: float = 0.0

    @property
    def built_days(self) -> int:
        return sum(1 for r in self.results if r.status == "ok")

    @property
    def skipped_days(self) -> int:
        return sum(1 for r in self.results if r.status == "skipped")

    @property
    def failed_days(self) -> int:
        return sum(1 for r in self.results if r.status == "failed")

    @property
    def has_failures(self) -> bool:
        return self.failed_days > 0

    def _record_failure(self, entry: DayPlanEntry, reason: str) -> None:
        logger.error("%s %s: %s", entry.symbol, entry.date, reason)
        self.results.append(
            DayAuditStats(
                exchange=self.exchange,
                symbol=entry.symbol,
                date=entry.date,
                depth=self.depth,
                freq_ms=self.freq_ms,
                engine_used=self.engine_used,
                status="failed",
                input_hours_found=entry.input_hours,
                error=reason,
            )
        )

    def summary_table(self) -> str:
        header = (
            f"{'Symbol':<10} {'Date':<11} {'Status':<8} {'Hrs':>3} "
            f"{'Rows':>9} {'Size':>10} {'Snaps':>5} {'SGap':>4} {'HRst':>4} "
            f"{'XPrn':>5} {'Time':>7}"
        )
        lines = [
            f"=== Orderbook Build Summary ({self.exchange} | Top-{self.depth} @ {self.freq_ms}ms | engine={self.engine_used}) ===",
            header,
            "-" * len(header),
        ]
        total_bytes = 0
        total_rows = 0
        for r in self.results:
            total_bytes += r.output_bytes
            total_rows += r.emitted_rows
            lines.append(
                f"{r.symbol:<10} {r.date:<11} {r.status:<8} {r.input_hours_found:>3} "
                f"{r.emitted_rows:>9,} {_format_bytes(r.output_bytes):>10} "
                f"{r.snapshots_applied:>5} {r.soft_gaps:>4} {r.hard_resets:>4} "
                f"{r.crossed_pruned_levels:>5} {r.elapsed_seconds:>6.1f}s"
            )
        lines.append("-" * len(header))
        lines.append(
            f"Built={self.built_days}, Skipped={self.skipped_days}, Failed={self.failed_days}, "
            f"Deferred={len(self.deferred)}, TotalRows={total_rows:,}, "
            f"TotalSize={_format_bytes(total_bytes)}, Elapsed={self.elapsed_seconds:.1f}s"
            + (" [PAUSED: LOW DISK]" if self.stopped_low_disk else "")
        )
        return "\n".join(lines)


class _BufferedParquetDayWriter:
    """Buffers chunk Arrow tables and writes uniform-size Zstd Parquet row groups."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        depth: int,
        row_group_size: int,
        compression: str,
        compression_level: int,
    ) -> None:
        self.tmp_path = tmp_path
        self.depth = depth
        self.schema = build_output_schema(depth)
        self.row_group_size = max(1, int(row_group_size))
        self.tmp_path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = pq.ParquetWriter(
            self.tmp_path,
            self.schema,
            compression=compression,
            compression_level=compression_level if compression == "zstd" else None,
        )
        self._pending: list[pa.Table] = []
        self._pending_rows = 0
        self.total_written_rows = 0
        self.crossed_output_rows = 0
        self.status_counts: dict[int, int] = {int(s): 0 for s in BookStatus}

    def append_batch(self, batch: GridBatchResult) -> None:
        if batch.num_rows == 0:
            return
        # Fast NumPy invariants & status distribution accounting before Arrow wrapping
        bp0 = batch.bid_prices[:, 0]
        ap0 = batch.ask_prices[:, 0]
        valid_bbo = (~np.isnan(bp0)) & (~np.isnan(ap0))
        if np.any(valid_bbo):
            self.crossed_output_rows += int(np.sum(bp0[valid_bbo] >= ap0[valid_bbo]))

        vals, cnts = np.unique(batch.book_status, return_counts=True)
        for v, c in zip(vals.tolist(), cnts.tolist()):
            self.status_counts[int(v)] = self.status_counts.get(int(v), 0) + int(c)

        table = batch.to_arrow_table(self.depth)
        self._pending.append(table)
        self._pending_rows += table.num_rows
        self._flush_full_row_groups()

    def _flush_full_row_groups(self) -> None:
        if self._pending_rows < self.row_group_size:
            return
        combined = (
            self._pending[0]
            if len(self._pending) == 1
            else pa.concat_tables(self._pending)
        )
        offset = 0
        total = combined.num_rows
        while total - offset >= self.row_group_size:
            rg = combined.slice(offset, self.row_group_size)
            self._writer.write_table(rg)
            self.total_written_rows += rg.num_rows
            offset += self.row_group_size

        if offset < total:
            rem = combined.slice(offset)
            self._pending = [rem]
            self._pending_rows = rem.num_rows
        else:
            self._pending = []
            self._pending_rows = 0

    def close(self) -> None:
        try:
            if self._pending:
                rem = (
                    self._pending[0]
                    if len(self._pending) == 1
                    else pa.concat_tables(self._pending)
                )
                if rem.num_rows > 0:
                    self._writer.write_table(rem)
                    self.total_written_rows += rem.num_rows
                self._pending = []
                self._pending_rows = 0
        finally:
            self._writer.close()

    def abort(self) -> None:
        try:
            self._writer.close()
        finally:
            self.tmp_path.unlink(missing_ok=True)


class OrderbookBuilder:
    """Orchestrates incremental, resumable conversion of raw hourly deltas into daily Top-N books."""

    def __init__(self, config: OrderbookBuildConfig) -> None:
        self.config = config

    def _resolve_candidate_dates(
        self,
        *,
        start_date: Optional[DateLike] = None,
        end_date: Optional[DateLike] = None,
        dates: Optional[Sequence[DateLike]] = None,
    ) -> list[str]:
        if dates is not None:
            return sorted({normalize_date(d).isoformat() for d in dates})
        all_dates = discover_orderbook_dates(self.config.input_dir, self.config.exchange)
        s_str = normalize_date(start_date).isoformat() if start_date is not None else None
        e_str = normalize_date(end_date).isoformat() if end_date is not None else None
        return [
            d
            for d in all_dates
            if (s_str is None or d >= s_str) and (e_str is None or d <= e_str)
        ]

    def _inspect_one_day(
        self,
        symbol: str,
        date_str: str,
        *,
        blocked_tail: bool,
        previous: Optional[DayAuditStats] = None,
    ) -> tuple[DayPlanEntry, dict[int, Path], Optional[Path], bool]:
        """Inspect readiness for a single day, avoiding input scans for already-built days."""

        def invalid_output(reason: str) -> tuple[DayPlanEntry, dict[int, Path], None, bool]:
            return (
                DayPlanEntry(
                    symbol=symbol,
                    date=date_str,
                    action="invalid_output",
                    input_hours=0,
                    has_next_day_h00=False,
                    has_prev_checkpoint=False,
                    error=reason,
                ),
                {},
                None,
                True,
            )

        invalid_reason = None
        if not self.config.overwrite and not blocked_tail:
            try:
                completed = completed_day(self.config, symbol, date_str, previous=previous)
            except ValueError as exc:
                invalid_reason = str(exc)
                logger.warning("Rechecking inputs for %s %s: %s", symbol, date_str, exc)
            except OSError as exc:
                # A transient storage error is not evidence that rebuilding is safe.
                return invalid_output(str(exc))
            else:
                if completed is not None:
                    audit, _ = completed
                    return (
                        DayPlanEntry(
                            symbol=symbol,
                            date=date_str,
                            action="skip_existing",
                            input_hours=audit.input_hours_found,
                            has_next_day_h00=audit.used_next_day_spillover,
                            has_prev_checkpoint=audit.used_prev_checkpoint,
                            existing=audit,
                        ),
                        {},
                        None,
                        False,
                    )

        prev_ckpt = checkpoint_path(
            self.config.output_dir, self.config.exchange, symbol, previous_date_str(date_str)
        )

        if blocked_tail:
            return (
                DayPlanEntry(
                    symbol=symbol,
                    date=date_str,
                    action="defer_inflight",
                    input_hours=0,
                    has_next_day_h00=False,
                    has_prev_checkpoint=prev_ckpt.is_file(),
                ),
                {},
                None,
                True,
            )

        try:
            hour_map, has_parts = find_hourly_orderbook_files(
                self.config.input_dir, self.config.exchange, symbol, date_str
            )
            next_h00, next_parts = find_next_day_h00(
                self.config.input_dir, self.config.exchange, symbol, date_str
            )
        except OSError as exc:
            return invalid_output(f"Cannot inspect raw input: {exc}")

        if has_parts or next_parts:
            return (
                DayPlanEntry(
                    symbol=symbol,
                    date=date_str,
                    action="defer_inflight",
                    input_hours=len(hour_map),
                    has_next_day_h00=next_h00 is not None,
                    has_prev_checkpoint=prev_ckpt.is_file(),
                ),
                hour_map,
                next_h00,
                True,
            )

        if not hour_map:
            if invalid_reason is not None:
                return invalid_output(f"{invalid_reason}, no raw hours to rebuild")
            return (
                DayPlanEntry(
                    symbol=symbol,
                    date=date_str,
                    action="empty",
                    input_hours=0,
                    has_next_day_h00=next_h00 is not None,
                    has_prev_checkpoint=prev_ckpt.is_file(),
                ),
                hour_map,
                next_h00,
                False,
            )

        if next_h00 is None and not self.config.allow_trailing_day:
            return (
                DayPlanEntry(
                    symbol=symbol,
                    date=date_str,
                    action="defer_no_next_day",
                    input_hours=len(hour_map),
                    has_next_day_h00=False,
                    has_prev_checkpoint=prev_ckpt.is_file(),
                ),
                hour_map,
                None,
                True,
            )

        if invalid_reason is not None and (len(hour_map) < 24 or next_h00 is None):
            try:
                error = repair_input_error(
                    self.config, symbol, date_str, set(hour_map), next_h00 is not None
                )
            except OSError as exc:
                return invalid_output(str(exc))
            if error:
                return invalid_output(error)

        return (
            DayPlanEntry(
                symbol=symbol,
                date=date_str,
                action="build",
                input_hours=len(hour_map),
                has_next_day_h00=next_h00 is not None,
                has_prev_checkpoint=prev_ckpt.is_file(),
            ),
            hour_map,
            next_h00,
            False,
        )

    def plan_symbol_dates(
        self,
        symbol: str,
        *,
        start_date: Optional[DateLike] = None,
        end_date: Optional[DateLike] = None,
        dates: Optional[Sequence[DateLike]] = None,
    ) -> list[DayPlanEntry]:
        """Inspect available input files and existing outputs without writing anything."""
        candidate_dates = self._resolve_candidate_dates(
            start_date=start_date, end_date=end_date, dates=dates
        )
        plan: list[DayPlanEntry] = []
        blocked_tail = False
        for d in candidate_dates:
            entry, _, _, blocked_tail = self._inspect_one_day(
                symbol, d, blocked_tail=blocked_tail, previous=plan[-1].existing if plan else None
            )
            plan.append(entry)
        return plan

    def _build_one_day(
        self,
        engine: OrderbookEngine,
        symbol: str,
        date_str: str,
        *,
        prev_checkpoint_sha256: Optional[str],
        hour_map: Optional[dict[int, Path]] = None,
        next_h00: Optional[Path] = None,
        next_h00_checked: bool = False,
    ) -> DayAuditStats:
        t0 = time.monotonic()
        cfg = self.config
        used_prev_checkpoint = prev_checkpoint_sha256 is not None
        day_start_ms, day_end_ms = utc_day_bounds_ms(date_str)
        if hour_map is None:
            hour_map, _ = find_hourly_orderbook_files(
                cfg.input_dir, cfg.exchange, symbol, date_str
            )
        missing_hours = [h for h in range(24) if h not in hour_map]
        if not next_h00_checked:
            next_h00, _ = find_next_day_h00(cfg.input_dir, cfg.exchange, symbol, date_str)

        out_path = daily_book_path(
            cfg.output_dir,
            cfg.exchange,
            symbol,
            date_str,
            depth=cfg.depth,
            freq_ms=cfg.freq_ms,
        )
        ckpt_file = checkpoint_path(cfg.output_dir, cfg.exchange, symbol, date_str)
        audit_file = audit_path(cfg.output_dir, cfg.exchange, symbol, date_str)

        enc_sym = encode_symbol(symbol)
        staging_tmp = (
            cfg.resolved_staging_dir
            / f"{cfg.exchange}_{enc_sym}_{date_str}_{os.getpid()}.parquet.tmp"
        )
        writer = _BufferedParquetDayWriter(
            staging_tmp,
            depth=cfg.depth,
            row_group_size=cfg.row_group_size,
            compression=cfg.compression,
            compression_level=cfg.compression_level,
        )

        day_metrics = EngineChunkMetrics()
        next_grid_ms = day_start_ms
        used_spillover = False

        try:
            ordered_hours = [(h, hour_map[h]) for h in range(24) if h in hour_map]
            spill_future: Optional[Future[RawOrderbookChunk]] = None

            if cfg.prefetch_workers > 1 and len(ordered_hours) > 1:
                with ThreadPoolExecutor(max_workers=cfg.prefetch_workers) as pool:
                    pending: deque[Future[RawOrderbookChunk]] = deque()
                    submit_idx = 0
                    while submit_idx < len(ordered_hours) and len(pending) < cfg.prefetch_workers:
                        _, hp = ordered_hours[submit_idx]
                        pending.append(
                            pool.submit(read_hourly_orderbook_chunk, hp, price_scale=cfg.price_scale)
                        )
                        submit_idx += 1

                    while pending:
                        chunk = pending.popleft().result()
                        if submit_idx < len(ordered_hours):
                            _, hp = ordered_hours[submit_idx]
                            pending.append(
                                pool.submit(read_hourly_orderbook_chunk, hp, price_scale=cfg.price_scale)
                            )
                            submit_idx += 1
                        elif spill_future is None and next_h00 is not None:
                            spill_future = pool.submit(
                                read_spillover_chunk,
                                next_h00,
                                day_end_ms,
                                price_scale=cfg.price_scale,
                            )

                        res = engine.process_chunk(
                            chunk,
                            next_grid_ms=next_grid_ms,
                            grid_end_ms=day_end_ms,
                            event_cutoff_ms=day_end_ms,
                        )
                        next_grid_ms = res.next_grid_ms
                        day_metrics.merge_inplace(res.metrics)
                        writer.append_batch(res)

                    if spill_future is not None:
                        spill_chunk = spill_future.result()
                        used_spillover = True
                        if spill_chunk.num_rows > 0:
                            res = engine.process_chunk(
                                spill_chunk,
                                next_grid_ms=next_grid_ms,
                                grid_end_ms=day_end_ms,
                                event_cutoff_ms=day_end_ms,
                            )
                            next_grid_ms = res.next_grid_ms
                            day_metrics.merge_inplace(res.metrics)
                            writer.append_batch(res)
            else:
                for _, h_path in ordered_hours:
                    chunk = read_hourly_orderbook_chunk(h_path, price_scale=cfg.price_scale)
                    res = engine.process_chunk(
                        chunk,
                        next_grid_ms=next_grid_ms,
                        grid_end_ms=day_end_ms,
                        event_cutoff_ms=day_end_ms,
                    )
                    next_grid_ms = res.next_grid_ms
                    day_metrics.merge_inplace(res.metrics)
                    writer.append_batch(res)

                # Lookahead into (D+1)/hour=00 for final ~200ms of day D event_time spillover
                if next_h00 is not None:
                    spill_chunk = read_spillover_chunk(
                        next_h00,
                        day_end_ms,
                        price_scale=cfg.price_scale,
                    )
                    used_spillover = True
                    if spill_chunk.num_rows > 0:
                        res = engine.process_chunk(
                            spill_chunk,
                            next_grid_ms=next_grid_ms,
                            grid_end_ms=day_end_ms,
                            event_cutoff_ms=day_end_ms,
                        )
                        next_grid_ms = res.next_grid_ms
                        day_metrics.merge_inplace(res.metrics)
                        writer.append_batch(res)

            # Flush remaining grid points up to day_end_ms (exclusive)
            tail_res = engine.flush_grid_until(
                next_grid_ms=next_grid_ms,
                grid_end_ms=day_end_ms,
            )
            next_grid_ms = tail_res.next_grid_ms
            day_metrics.merge_inplace(tail_res.metrics)
            writer.append_batch(tail_res)
            writer.close()

            # Self-verification on staged Parquet before atomic delivery
            expected_rows = cfg.rows_per_day
            if writer.total_written_rows != expected_rows:
                raise RuntimeError(
                    f"Row count mismatch for {symbol} {date_str}: "
                    f"written={writer.total_written_rows}, expected={expected_rows}"
                )
            if writer.crossed_output_rows > 0:
                raise RuntimeError(
                    f"Crossed orderbook detected in output for {symbol} {date_str}: "
                    f"{writer.crossed_output_rows} rows"
                )
            with pq.ParquetFile(staging_tmp) as staged:
                pf_meta = staged.metadata
            if pf_meta is None or pf_meta.num_rows != expected_rows:
                raise RuntimeError(
                    f"Staged Parquet footer check failed for {symbol} {date_str}"
                )

            # Invalidate the old commit marker before replacing either member of the pair.
            # An interrupted overwrite must never leave a reusable mixed generation.
            staged_bytes = staging_tmp.stat().st_size
            audit_file.unlink(missing_ok=True)
            _atomic_deliver_file(staging_tmp, out_path)
            delivered = out_path.stat()
            if delivered.st_size != staged_bytes:
                raise RuntimeError(f"Incomplete Parquet delivery for {symbol} {date_str}")

            # Persist exact end-of-day checkpoint after Parquet succeeds
            ckpt = engine.export_checkpoint(cfg.exchange, symbol, date_str)
            save_checkpoint(ckpt, ckpt_file)
            payload = ckpt_file.read_bytes()
            persisted = decode_checkpoint(payload, ckpt_file)
            if any(
                not np.array_equal(value, getattr(persisted, key))
                for key, value in vars(ckpt).items()
            ):
                raise RuntimeError(f"Checkpoint readback mismatch for {symbol} {date_str}")

            status_counts_named = {
                BookStatus(k).name: v for k, v in sorted(writer.status_counts.items())
            }
            stats = DayAuditStats(
                exchange=cfg.exchange,
                symbol=symbol,
                date=date_str,
                depth=cfg.depth,
                freq_ms=cfg.freq_ms,
                engine_used=engine.engine_name,
                status="ok",
                input_hours_found=len(hour_map),
                missing_hours=missing_hours,
                used_prev_checkpoint=used_prev_checkpoint,
                used_next_day_spillover=used_spillover,
                raw_rows=day_metrics.raw_rows,
                update_events=day_metrics.update_events,
                duplicate_or_stale_events=day_metrics.duplicate_or_stale_events,
                snapshots_seen=day_metrics.snapshots_seen,
                snapshots_applied=day_metrics.snapshots_applied,
                noop_events=day_metrics.noop_events,
                soft_gaps=day_metrics.soft_gaps,
                hard_resets=day_metrics.hard_resets,
                crossed_pruned_levels=day_metrics.crossed_pruned_levels,
                emitted_rows=writer.total_written_rows,
                status_counts=status_counts_named,
                crossed_output_rows=writer.crossed_output_rows,
                end_bids_depth=ckpt.num_bids,
                end_asks_depth=ckpt.num_asks,
                end_book_status=int(ckpt.base_status),
                output_path=str(out_path),
                output_bytes=delivered.st_size,
                output_mtime_ns=delivered.st_mtime_ns,
                checkpoint_path=str(ckpt_file),
                checkpoint_sha256=hashlib.sha256(payload).hexdigest(),
                prev_checkpoint_sha256=prev_checkpoint_sha256,
                replay_config=replay_config(cfg),
                elapsed_seconds=round(time.monotonic() - t0, 3),
            )
            save_audit_json(stats, audit_file)
            return stats
        except BaseException as exc:
            writer.abort()
            if isinstance(exc, KeyboardInterrupt):
                raise
            logger.exception("Failed building orderbook for %s %s: %s", symbol, date_str, exc)
            return DayAuditStats(
                exchange=cfg.exchange,
                symbol=symbol,
                date=date_str,
                depth=cfg.depth,
                freq_ms=cfg.freq_ms,
                engine_used=engine.engine_name,
                status="failed",
                input_hours_found=len(hour_map),
                missing_hours=missing_hours,
                used_prev_checkpoint=used_prev_checkpoint,
                used_next_day_spillover=used_spillover,
                elapsed_seconds=round(time.monotonic() - t0, 3),
                error=f"{type(exc).__name__}: {exc}",
            )

    def build_batch(
        self,
        symbols: Sequence[str],
        *,
        start_date: Optional[DateLike] = None,
        end_date: Optional[DateLike] = None,
        dates: Optional[Sequence[DateLike]] = None,
        max_days_per_symbol: Optional[int] = None,
    ) -> BatchBuildResult:
        """Build daily Top-N orderbook Parquet files across one or more symbols sequentially."""
        t0 = time.monotonic()
        cfg = self.config
        cfg.resolved_staging_dir.mkdir(parents=True, exist_ok=True)
        Path(cfg.output_dir).expanduser().resolve().mkdir(parents=True, exist_ok=True)

        clean_symbols = [s.strip() for s in symbols if s and s.strip()]
        if not clean_symbols:
            raise ValueError("At least one symbol must be specified.")

        probe_engine = create_engine(cfg)
        engine_name = probe_engine.engine_name
        probe_engine.close()

        batch_res = BatchBuildResult(
            exchange=cfg.exchange,
            depth=cfg.depth,
            freq_ms=cfg.freq_ms,
            engine_used=engine_name,
        )

        for symbol in clean_symbols:
            candidate_dates = self._resolve_candidate_dates(
                start_date=start_date,
                end_date=end_date,
                dates=dates,
            )
            built_count = 0
            blocked_tail = False
            engine: Optional[OrderbookEngine] = None
            previous: Optional[DayAuditStats] = None

            try:
                for d in candidate_dates:
                    if max_days_per_symbol is not None and built_count >= max_days_per_symbol:
                        break

                    entry, hour_map, next_h00, blocked_tail = self._inspect_one_day(
                        symbol, d, blocked_tail=blocked_tail, previous=previous
                    )
                    if entry.error is not None:
                        batch_res._record_failure(entry, entry.error)
                        break
                    if entry.action in ("defer_inflight", "defer_no_next_day", "empty"):
                        batch_res.deferred.append(entry)
                        if blocked_tail:
                            break
                        continue

                    if entry.action == "skip_existing":
                        assert entry.existing is not None
                        previous = entry.existing
                        batch_res.results.append(replace(previous, status="skipped", elapsed_seconds=0.0))
                        # Drop in-memory engine so subsequent build reloads exact disk checkpoint
                        if engine is not None:
                            engine.close()
                            engine = None
                        continue

                    # Disk space safety check before starting day (critical for Colab DriveFS)
                    if cfg.min_free_gib > 0:
                        stage_free = _free_gib(cfg.resolved_staging_dir)
                        out_free = _free_gib(Path(cfg.output_dir).expanduser().resolve())
                        if stage_free < cfg.min_free_gib or out_free < cfg.min_free_gib:
                            logger.warning(
                                "Low free disk space (staging=%.2f GiB, output=%.2f GiB < %.2f GiB). "
                                "Pausing safely before %s %s; re-run later to resume.",
                                stage_free,
                                out_free,
                                cfg.min_free_gib,
                                symbol,
                                entry.date,
                            )
                            batch_res.stopped_low_disk = True
                            break

                    prev_d = previous_date_str(entry.date)
                    if engine is None or previous is None or previous.date != prev_d:
                        if engine is not None:
                            engine.close()
                        engine = create_engine(cfg)
                        try:
                            prior = completed_day(cfg, symbol, prev_d, restore=True)
                        except (ValueError, OSError) as exc:
                            error = f"Cannot resume {symbol} from {prev_d}: {exc}. Rebuild {prev_d} first."
                            batch_res._record_failure(entry, error)
                            break
                        previous = None
                        if prior is not None:
                            previous, ckpt = prior
                            assert ckpt is not None
                            engine.load_checkpoint(ckpt)
                            logger.info(
                                "Loaded checkpoint %s for %s %s (bids=%d, asks=%d, status=%s)",
                                previous.checkpoint_path,
                                symbol,
                                entry.date,
                                ckpt.num_bids,
                                ckpt.num_asks,
                                BookStatus(ckpt.base_status).name,
                            )

                    logger.info(
                        "Building %s %s (%d input hrs, prev_ckpt=%s, engine=%s)...",
                        symbol,
                        entry.date,
                        entry.input_hours,
                        previous is not None,
                        engine.engine_name,
                    )
                    day_stats = self._build_one_day(
                        engine,
                        symbol,
                        entry.date,
                        prev_checkpoint_sha256=previous.checkpoint_sha256 if previous else None,
                        hour_map=hour_map,
                        next_h00=next_h00,
                        next_h00_checked=True,
                    )
                    batch_res.results.append(day_stats)
                    if day_stats.status == "ok":
                        previous = day_stats
                        built_count += 1
                        logger.info(
                            "Done %s %s -> %s (%d rows, %.2fs, snaps=%d, sgap=%d, hrst=%d, xprn=%d)",
                            symbol,
                            entry.date,
                            _format_bytes(day_stats.output_bytes),
                            day_stats.emitted_rows,
                            day_stats.elapsed_seconds,
                            day_stats.snapshots_applied,
                            day_stats.soft_gaps,
                            day_stats.hard_resets,
                            day_stats.crossed_pruned_levels,
                        )
                    else:
                        # Reset in-memory engine after failure so state never leaks
                        engine.close()
                        engine = None
                        break
            finally:
                if engine is not None:
                    engine.close()

            if batch_res.stopped_low_disk:
                break

        batch_res.elapsed_seconds = round(time.monotonic() - t0, 3)
        return batch_res


def build_orderbook_batch(
    symbols: Sequence[str],
    *,
    input_dir: Path | str,
    output_dir: Path | str,
    exchange: str = "binance_futures",
    start_date: Optional[DateLike] = None,
    end_date: Optional[DateLike] = None,
    dates: Optional[Sequence[DateLike]] = None,
    depth: int = 20,
    freq_ms: int = 100,
    soft_gap_ms: int = 10_000,
    soft_recovery_ms: int = 30_000,
    warmup_ms: int = 60_000,
    stale_ms: int = 5_000,
    max_book_levels: int = 2_000,
    reanchor_mode: str = "always",
    engine: str = "auto",
    compression: str = "zstd",
    compression_level: int = 3,
    row_group_size: int = 86_400,
    prefetch_workers: int = 1,
    min_free_gib: float = 10.0,
    overwrite: bool = False,
    allow_trailing_day: bool = False,
    staging_dir: Optional[Path | str] = None,
    max_days_per_symbol: Optional[int] = None,
) -> BatchBuildResult:
    """Convenience entry point to reconstruct daily Top-N full orderbook Parquets."""
    cfg = OrderbookBuildConfig(
        exchange=exchange,
        input_dir=Path(input_dir),
        output_dir=Path(output_dir),
        depth=depth,
        freq_ms=freq_ms,
        soft_gap_ms=soft_gap_ms,
        soft_recovery_ms=soft_recovery_ms,
        warmup_ms=warmup_ms,
        stale_ms=stale_ms,
        max_book_levels=max_book_levels,
        reanchor_mode=reanchor_mode,  # type: ignore[arg-type]
        engine=engine,  # type: ignore[arg-type]
        compression=compression,
        compression_level=compression_level,
        row_group_size=row_group_size,
        prefetch_workers=prefetch_workers,
        min_free_gib=min_free_gib,
        overwrite=overwrite,
        allow_trailing_day=allow_trailing_day,
        staging_dir=Path(staging_dir) if staging_dir is not None else None,
    )
    builder = OrderbookBuilder(cfg)
    return builder.build_batch(
        symbols=symbols,
        start_date=start_date,
        end_date=end_date,
        dates=dates,
        max_days_per_symbol=max_days_per_symbol,
    )
