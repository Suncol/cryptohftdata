"""Check daily publication and checkpoint continuity without opening a book Parquet."""

from __future__ import annotations

import hashlib
import json
import stat
from dataclasses import replace
from pathlib import Path

from .config import (
    BookStatus,
    OrderbookBuildConfig,
    audit_path,
    checkpoint_path,
    daily_book_path,
    encode_symbol,
    next_date_str,
    previous_date_str,
)
from .state import BookCheckpoint, DayAuditStats, decode_checkpoint


def replay_config(cfg: OrderbookBuildConfig) -> dict[str, int | str]:
    """Only settings that affect replay, independent of engine and storage options."""
    return {
        "price_scale": cfg.price_scale,
        "max_book_levels": cfg.max_book_levels,
        "reanchor_mode": cfg.reanchor_mode,
        "soft_gap_ms": cfg.soft_gap_ms,
        "soft_recovery_ms": cfg.soft_recovery_ms,
        "warmup_ms": cfg.warmup_ms,
        "stale_ms": cfg.stale_ms,
    }


def _parse_audit(raw: object) -> DayAuditStats:
    if not isinstance(raw, dict):
        raise ValueError("invalid audit")
    try:
        audit = DayAuditStats(**raw)
    except TypeError as exc:
        raise ValueError("malformed audit") from exc

    # Dataclasses accept arbitrary JSON values, including nulls in numeric columns.
    for key in (
        "depth",
        "freq_ms",
        "emitted_rows",
        "output_bytes",
        "crossed_output_rows",
        "input_hours_found",
        "snapshots_applied",
        "soft_gaps",
        "hard_resets",
        "crossed_pruned_levels",
        "end_bids_depth",
        "end_asks_depth",
        "end_book_status",
    ):
        if type(raw.get(key)) is not int or raw[key] < 0:
            raise ValueError(f"invalid audit field {key}")
    for key in ("used_prev_checkpoint", "used_next_day_spillover"):
        if type(raw.get(key)) is not bool:
            raise ValueError(f"invalid audit field {key}")
    BookStatus(audit.end_book_status)
    counts = audit.status_counts
    if (
        not 1 <= audit.input_hours_found <= 24
        or not isinstance(counts, dict)
        or any(type(v) is not int or v < 0 for v in counts.values())
        or sum(counts.values()) != audit.emitted_rows
    ):
        raise ValueError("inconsistent audit counts")
    return audit


def _lookahead_arrived(cfg: OrderbookBuildConfig, symbol: str, day: str) -> bool:
    # Only a provisional trailing day needs this probe. Never open the input file.
    path = (
        Path(cfg.input_dir).expanduser()
        / f"exchange={cfg.exchange}"
        / "data_type=orderbook"
        / f"date={next_date_str(day)}"
        / "hour=00"
        / f"{encode_symbol(symbol)}.parquet"
    )
    return path.is_file()


def repair_input_error(
    cfg: OrderbookBuildConfig,
    symbol: str,
    day: str,
    hours: set[int],
    has_lookahead: bool,
) -> str | None:
    """Prevent automatic repair from replacing a day with less input than before."""
    marker = audit_path(cfg.output_dir, cfg.exchange, symbol, day)
    try:
        prior = _parse_audit(json.loads(marker.read_text(encoding="utf-8")))
    except (FileNotFoundError, ValueError):
        return None  # No reliable record of earlier inputs.
    if prior.status != "ok" or (prior.exchange, prior.symbol, prior.date) != (
        cfg.exchange,
        symbol,
        day,
    ):
        return None
    if prior.used_next_day_spillover and not has_lookahead:
        return "Cannot repair without the previously used next-day hour 00"
    if len(hours) < prior.input_hours_found:
        return f"Cannot repair from {len(hours)} hours, previously used {prior.input_hours_found}"
    missing = prior.missing_hours
    if isinstance(missing, list) and all(type(h) is int and 0 <= h < 24 for h in missing):
        used = set(range(24)).difference(missing)
        if len(used) == prior.input_hours_found and not used.issubset(hours):
            return f"Cannot repair without previously used hours {sorted(used - hours)}"
    return None


def completed_day(
    cfg: OrderbookBuildConfig,
    symbol: str,
    day: str,
    *,
    previous: DayAuditStats | None = None,
    restore: bool = False,
) -> tuple[DayAuditStats, BookCheckpoint | None] | None:
    """Return None for a cold start, raise ValueError for an incomplete publication.

    Only the small audit and checkpoint are read. A new-format checkpoint is
    decompressed only at the resume boundary. Legacy audits lack a digest.
    """
    args = (cfg.output_dir, cfg.exchange, symbol, day)
    book = daily_book_path(*args, depth=cfg.depth, freq_ms=cfg.freq_ms)
    marker = audit_path(*args)
    checkpoint = checkpoint_path(*args)
    try:
        raw = json.loads(marker.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if book.exists() or checkpoint.exists():
            raise ValueError("missing success audit") from None
        return None

    audit = _parse_audit(raw)
    if (
        audit.status != "ok"
        or audit.error is not None
        or (audit.exchange, audit.symbol, audit.date) != (cfg.exchange, symbol, day)
        or (audit.depth, audit.freq_ms) != (cfg.depth, cfg.freq_ms)
        or audit.emitted_rows != cfg.rows_per_day
        or audit.crossed_output_rows != 0
    ):
        raise ValueError("incompatible or incomplete audit")
    if not audit.used_next_day_spillover and (
        not cfg.allow_trailing_day or _lookahead_arrived(cfg, symbol, day)
    ):
        raise ValueError("trailing day needs next-day lookahead")

    legacy = not raw.keys() & {
        "checkpoint_sha256",
        "prev_checkpoint_sha256",
        "output_mtime_ns",
        "replay_config",
    }
    if legacy:
        if replay_config(cfg) != replay_config(OrderbookBuildConfig()):
            raise ValueError("legacy audit cannot verify non-default replay settings")
    elif audit.replay_config != replay_config(cfg):
        raise ValueError("replay settings changed")

    try:
        info = book.stat()
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_size <= 0
            or info.st_size != audit.output_bytes
            or (not legacy and info.st_mtime_ns != audit.output_mtime_ns)
        ):
            raise ValueError("book size or modification time changed")
        payload = checkpoint.read_bytes()
    except (FileNotFoundError, IsADirectoryError) as exc:
        raise ValueError("missing book or checkpoint") from exc
    digest = hashlib.sha256(payload).hexdigest()
    if not legacy and digest != audit.checkpoint_sha256:
        raise ValueError("checkpoint digest mismatch")

    prev_day = previous_date_str(day)
    prev_path = checkpoint_path(cfg.output_dir, cfg.exchange, symbol, prev_day)
    if previous is not None and previous.date == prev_day:
        parent = previous.checkpoint_sha256
    else:
        parent = hashlib.sha256(prev_path.read_bytes()).hexdigest() if prev_path.is_file() else None
    if audit.used_prev_checkpoint != (parent is not None) or (
        not legacy and audit.prev_checkpoint_sha256 != parent
    ):
        raise ValueError("previous checkpoint changed")
    # Before digests were recorded a newer parent is evidence of an intervening rebuild.
    if legacy and parent is not None and prev_path.stat().st_mtime_ns > marker.stat().st_mtime_ns:
        raise ValueError("previous checkpoint is newer than the legacy audit")

    state = None
    if restore or legacy:
        state = decode_checkpoint(payload, checkpoint)
        if (
            (state.exchange, state.symbol, state.date) != (cfg.exchange, symbol, day)
            or state.price_scale != cfg.price_scale
            or state.num_bids != audit.end_bids_depth
            or state.num_asks != audit.end_asks_depth
            or state.base_status != audit.end_book_status
        ):
            raise ValueError("checkpoint does not match audit")

    return replace(
        audit,
        output_path=str(book),
        checkpoint_path=str(checkpoint),
        checkpoint_sha256=digest,
    ), state
