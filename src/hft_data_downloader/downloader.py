"""Core module for downloading daily and batched CryptoHFTData datasets.

Supports two complementary download modes:

1. ``mode="bulk"`` (default, recommended):
   Uses :meth:`cryptohftdata.CryptoHFTDataClient.download_bulk` to stream hourly
   Parquet files directly from R2 S3 (with automatic Worker API fallback).
   This avoids loading giant ``orderbook`` days (~240M rows / 30+ GiB in pandas)
   into RAM, supports manifest-based resume, and scales cleanly to batch runs.
   Optionally merges hourly files into one daily Parquet file per dataset via
   streaming PyArrow row-group writes (``merge_daily=True``).

2. ``mode="dataframe"``:
   Calls the SDK's ``get_trades``, ``get_orderbook``, ``get_mark_price``,
   ``get_open_interest``, and ``get_liquidations`` methods directly and saves
   each daily DataFrame to Parquet, clearing the client cache after every
   dataset. Best for low-volume symbols, non-orderbook datasets, or high-RAM
   machines.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, Sequence, Union
from urllib.parse import quote

import cryptohftdata as chd
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from cryptohftdata.bulk import parse_object_key, stored_data_type
from cryptohftdata.exceptions import AuthenticationError

from .config import (
    DATASET_METHOD_MAP,
    DEFAULT_DATASETS,
    BulkLayout,
    BulkTransport,
    DownloadMode,
    normalize_datasets,
    resolve_api_key,
)

logger = logging.getLogger(__name__)

DateLike = Union[str, date, datetime]


def normalize_date(value: DateLike) -> date:
    """Parse a date string (``YYYY-MM-DD``), ``date``, or ``datetime`` into UTC date."""
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            return value.astimezone(timezone.utc).date()
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        try:
            return date.fromisoformat(text)
        except ValueError:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            return normalize_date(parsed)
    raise ValueError(f"Unsupported date value: {value!r}")


def iter_date_strings(
    start_date: DateLike,
    end_date: Optional[DateLike] = None,
) -> list[str]:
    """Return inclusive ``YYYY-MM-DD`` date strings from ``start_date`` to ``end_date``."""
    start = normalize_date(start_date)
    end = normalize_date(end_date) if end_date is not None else start
    if start > end:
        raise ValueError(
            f"start_date ({start.isoformat()}) must be <= end_date ({end.isoformat()})"
        )
    days = (end - start).days + 1
    return [(start + timedelta(days=offset)).isoformat() for offset in range(days)]


def _normalize_date_list(
    start_date: Optional[DateLike] = None,
    end_date: Optional[DateLike] = None,
    dates: Optional[Sequence[DateLike]] = None,
) -> list[str]:
    if dates is not None:
        resolved = sorted({normalize_date(d).isoformat() for d in dates})
        if not resolved:
            raise ValueError("dates must contain at least one date.")
        return resolved
    if start_date is None:
        raise ValueError("Either start_date or dates must be provided.")
    return iter_date_strings(start_date, end_date)


def _group_contiguous_dates(date_strings: Sequence[str]) -> list[tuple[str, str]]:
    """Collapse sorted ``YYYY-MM-DD`` strings into contiguous ``(start, end)`` spans."""
    if not date_strings:
        return []
    parsed = sorted({date.fromisoformat(d) for d in date_strings})
    spans: list[tuple[str, str]] = []
    span_start = parsed[0]
    prev = parsed[0]
    for current in parsed[1:]:
        if current == prev + timedelta(days=1):
            prev = current
        else:
            spans.append((span_start.isoformat(), prev.isoformat()))
            span_start = current
            prev = current
    spans.append((span_start.isoformat(), prev.isoformat()))
    return spans


def _normalize_symbols(symbols: Sequence[str]) -> list[str]:
    if isinstance(symbols, str):
        symbols = [symbols]
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in symbols:
        symbol = raw.strip()
        if not symbol:
            continue
        if symbol not in seen:
            seen.add(symbol)
            cleaned.append(symbol)
    if not cleaned:
        raise ValueError("At least one symbol must be specified.")
    return cleaned


def _encode_symbol_for_path(symbol: str) -> str:
    """Mirror ``cryptohftdata.bulk.encode_symbol_for_path`` for local path lookup."""
    return quote(symbol, safe="-.")


def find_bulk_files(
    output_dir: Path,
    exchange: str,
    symbol: str,
    date_str: str,
    dataset: str,
    layout: BulkLayout = "hive",
) -> list[Path]:
    """Locate downloaded hourly Parquet files for one ``(exchange, symbol, date, dataset)``."""
    root = Path(output_dir).expanduser().resolve()
    encoded_symbol = _encode_symbol_for_path(symbol)
    stored_type = stored_data_type(dataset)

    found: list[Path] = []
    for hour in range(24):
        hour_str = f"{hour:02d}"
        if layout == "hive":
            candidate = (
                root
                / f"exchange={exchange}"
                / f"data_type={dataset}"
                / f"date={date_str}"
                / f"hour={hour_str}"
                / f"{encoded_symbol}.parquet"
            )
        else:
            candidate = (
                root
                / exchange
                / date_str
                / hour_str
                / f"{encoded_symbol}_{stored_type}.parquet"
            )
        if candidate.is_file():
            found.append(candidate)
    return found


def daily_parquet_path(
    output_dir: Path,
    exchange: str,
    symbol: str,
    date_str: str,
    dataset: str,
) -> Path:
    """Canonical path for a single merged/daily Parquet file."""
    root = Path(output_dir).expanduser().resolve()
    encoded_symbol = _encode_symbol_for_path(symbol)
    return root / "daily" / exchange / encoded_symbol / date_str / f"{dataset}.parquet"


def inspect_parquet_files(paths: Sequence[Path]) -> tuple[int, int]:
    """Return ``(total_rows, total_bytes)`` reading only Parquet footer metadata."""
    total_rows = 0
    total_bytes = 0
    for path in paths:
        if not path.is_file():
            continue
        total_bytes += path.stat().st_size
        metadata = pq.ParquetFile(path).metadata
        if metadata is not None:
            total_rows += metadata.num_rows
    return total_rows, total_bytes


def preview_parquet_files(paths: Sequence[Path], n: int = 5) -> pd.DataFrame:
    """Read up to ``n`` rows from Parquet files using streaming batches (low RAM)."""
    if n <= 0:
        return pd.DataFrame()
    chunks: list[pd.DataFrame] = []
    remaining = n
    for path in paths:
        if not path.is_file() or remaining <= 0:
            continue
        parquet_file = pq.ParquetFile(path)
        if parquet_file.metadata is not None and parquet_file.metadata.num_rows == 0:
            continue
        for batch in parquet_file.iter_batches(batch_size=remaining):
            frame = batch.to_pandas()
            if not frame.empty:
                chunks.append(frame.head(remaining))
                remaining -= len(chunks[-1])
            if remaining <= 0:
                break
        if remaining <= 0:
            break
    if not chunks:
        return pd.DataFrame()
    return pd.concat(chunks, ignore_index=True)


def _unify_parquet_schemas(paths: Sequence[Path]) -> pa.Schema:
    schemas = [pq.read_schema(path) for path in paths]
    if len(schemas) == 1:
        return schemas[0]
    try:
        return pa.unify_schemas(schemas, promote_options="permissive")
    except TypeError:
        return pa.unify_schemas(schemas)


def _align_table_to_schema(table: pa.Table, target_schema: pa.Schema) -> pa.Table:
    """Align column set and Arrow types of ``table`` to ``target_schema``."""
    if table.schema.equals(target_schema, check_metadata=False):
        return table

    arrays: list[pa.Array | pa.ChunkedArray] = []
    num_rows = table.num_rows
    existing = set(table.schema.names)
    for field_spec in target_schema:
        if field_spec.name in existing:
            col = table.column(field_spec.name)
            if col.type != field_spec.type:
                col = col.cast(field_spec.type)
            arrays.append(col)
        else:
            arrays.append(pa.nulls(num_rows, type=field_spec.type))
    return pa.Table.from_arrays(arrays, schema=target_schema)


def merge_hourly_parquet_files(
    hourly_paths: Sequence[Path],
    dest_path: Path,
    *,
    dataset: str,
    overwrite: bool = False,
    compression: str = "zstd",
) -> Path:
    """Merge sorted hourly Parquet files into one daily Parquet file with low memory.

    For ``open_interest`` (tiny dataset), also deduplicates ``timestamp`` keeping
    the newest row, matching :meth:`cryptohftdata.CryptoHFTDataClient.get_open_interest`.
    For all other datasets (including huge ``orderbook`` files), copies one Parquet
    row group at a time through :class:`pyarrow.parquet.ParquetWriter`.
    """
    if not hourly_paths:
        raise ValueError("hourly_paths cannot be empty.")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.is_file() and not overwrite:
        return dest_path

    tmp_path = dest_path.with_name(dest_path.name + ".tmp")
    try:
        if dataset == "open_interest":
            frames = [pd.read_parquet(path) for path in hourly_paths]
            df = pd.concat(frames, ignore_index=True)
            if not df.empty and "timestamp" in df.columns:
                if not df["timestamp"].is_monotonic_increasing:
                    df = df.sort_values("timestamp", kind="stable")
                df = df.drop_duplicates(subset=["timestamp"], keep="last").reset_index(
                    drop=True
                )
            df.to_parquet(tmp_path, index=False, compression=compression)
        else:
            unified_schema = _unify_parquet_schemas(hourly_paths)
            with pq.ParquetWriter(
                tmp_path, unified_schema, compression=compression
            ) as writer:
                for path in hourly_paths:
                    pf = pq.ParquetFile(path)
                    for rg_idx in range(pf.num_row_groups):
                        rg_table = pf.read_row_group(rg_idx)
                        if rg_table.num_rows == 0:
                            continue
                        aligned = _align_table_to_schema(rg_table, unified_schema)
                        writer.write_table(aligned)

        os.replace(tmp_path, dest_path)
        return dest_path
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{size} B"


@dataclass
class DatasetDownloadResult:
    """Download outcome for a single ``(exchange, symbol, date, dataset)``."""

    exchange: str
    symbol: str
    date: str
    dataset: str
    mode: str
    status: str  # "ok", "skipped", "empty", "partial", "failed"
    files: int = 0
    rows: int = 0
    bytes_on_disk: int = 0
    elapsed_seconds: float = 0.0
    paths: list[Path] = field(default_factory=list)
    merged_path: Optional[Path] = None
    failed_keys: list[dict[str, str]] = field(default_factory=list)
    error: Optional[str] = None

    @property
    def primary_paths(self) -> list[Path]:
        """Preferred Parquet path(s) to read for this dataset."""
        if self.merged_path is not None and self.merged_path.is_file():
            return [self.merged_path]
        return self.paths

    def preview(self, n: int = 5) -> pd.DataFrame:
        """Safely preview the first ``n`` rows without loading full files into RAM."""
        return preview_parquet_files(self.primary_paths, n=n)

    def to_dict(self) -> dict[str, Any]:
        return {
            "exchange": self.exchange,
            "symbol": self.symbol,
            "date": self.date,
            "dataset": self.dataset,
            "mode": self.mode,
            "status": self.status,
            "files": self.files,
            "rows": self.rows,
            "bytes_on_disk": self.bytes_on_disk,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "paths": [str(p) for p in self.paths],
            "merged_path": str(self.merged_path) if self.merged_path else None,
            "failed_keys": self.failed_keys,
            "error": self.error,
        }


@dataclass
class SymbolDayDownloadResult:
    """Download outcome for all requested datasets of one symbol on one UTC day."""

    exchange: str
    symbol: str
    date: str
    mode: str
    transport: Optional[str] = None
    datasets: dict[str, DatasetDownloadResult] = field(default_factory=dict)
    elapsed_seconds: float = 0.0

    @property
    def total_files(self) -> int:
        return sum(item.files for item in self.datasets.values())

    @property
    def total_rows(self) -> int:
        return sum(item.rows for item in self.datasets.values())

    @property
    def total_bytes(self) -> int:
        return sum(item.bytes_on_disk for item in self.datasets.values())

    @property
    def failed_datasets(self) -> list[str]:
        return [
            name
            for name, item in self.datasets.items()
            if item.status in ("failed", "partial")
        ]

    @property
    def has_failures(self) -> bool:
        return bool(self.failed_datasets)

    def summary_table(self) -> str:
        header = (
            f"{'Dataset':<15} {'Status':<9} {'Files':>6} "
            f"{'Rows':>14} {'Disk Size':>12}  Location"
        )
        lines = [
            f"=== {self.exchange} | {self.symbol} | {self.date} "
            f"(mode={self.mode}{f', transport={self.transport}' if self.transport else ''}, "
            f"elapsed={self.elapsed_seconds:.1f}s) ===",
            header,
            "-" * len(header),
        ]
        for name, item in self.datasets.items():
            if item.merged_path is not None:
                loc = str(item.merged_path)
            elif item.paths:
                loc = str(item.paths[0].parent.parent)
            else:
                loc = item.error or "-"
            lines.append(
                f"{name:<15} {item.status:<9} {item.files:>6} "
                f"{item.rows:>14,} {_format_bytes(item.bytes_on_disk):>12}  {loc}"
            )
        lines.append("-" * len(header))
        lines.append(
            f"{'TOTAL':<15} {'':<9} {self.total_files:>6} "
            f"{self.total_rows:>14,} {_format_bytes(self.total_bytes):>12}"
        )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "exchange": self.exchange,
            "symbol": self.symbol,
            "date": self.date,
            "mode": self.mode,
            "transport": self.transport,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "total_files": self.total_files,
            "total_rows": self.total_rows,
            "total_bytes": self.total_bytes,
            "has_failures": self.has_failures,
            "datasets": {k: v.to_dict() for k, v in self.datasets.items()},
        }


@dataclass
class BatchDownloadResult:
    """Aggregated outcome for a multi-symbol / multi-day batch download."""

    exchange: str
    symbols: list[str]
    dates: list[str]
    datasets: list[str]
    mode: str
    output_dir: Path
    results: list[SymbolDayDownloadResult] = field(default_factory=list)
    elapsed_seconds: float = 0.0

    @property
    def total_files(self) -> int:
        return sum(item.total_files for item in self.results)

    @property
    def total_rows(self) -> int:
        return sum(item.total_rows for item in self.results)

    @property
    def total_bytes(self) -> int:
        return sum(item.total_bytes for item in self.results)

    @property
    def has_failures(self) -> bool:
        return any(item.has_failures for item in self.results)

    def summary_table(self) -> str:
        blocks = [item.summary_table() for item in self.results]
        blocks.append(
            f"\nBatch summary: {len(self.symbols)} symbol(s) x {len(self.dates)} day(s), "
            f"{self.total_files} file(s), {self.total_rows:,} rows, "
            f"{_format_bytes(self.total_bytes)}, elapsed={self.elapsed_seconds:.1f}s"
        )
        return "\n\n".join(blocks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "exchange": self.exchange,
            "symbols": self.symbols,
            "dates": self.dates,
            "datasets": self.datasets,
            "mode": self.mode,
            "output_dir": str(self.output_dir),
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "total_files": self.total_files,
            "total_rows": self.total_rows,
            "total_bytes": self.total_bytes,
            "has_failures": self.has_failures,
            "results": [item.to_dict() for item in self.results],
        }

    def save_summary(self, path: Union[str, Path]) -> Path:
        """Atomically persist the batch download report as JSON."""
        target = Path(path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp, target)
        return target


class DailyHFTDownloader:
    """Reusable downloader for pulling all HFT datasets for one or many symbol-days.

    Use as a context manager to reuse HTTP connection pools and JWT tokens
    across an entire batch job::

        with DailyHFTDownloader(api_key="...") as downloader:
            res = downloader.download_symbol_day("BTCUSDT", "2026-11-26")
            print(res.summary_table())
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        base_url: Optional[str] = None,
        timeout: int = 60,
        max_retries: int = 3,
        rate_limit: Optional[int] = None,
        use_jwt: bool = True,
        env_path: Optional[Union[str, Path]] = None,
        client: Optional[chd.CryptoHFTDataClient] = None,
    ) -> None:
        self._owns_client = client is None
        self.api_key = resolve_api_key(api_key, env_path=env_path)
        if client is not None:
            self.client = client
        else:
            self.client = chd.CryptoHFTDataClient(
                api_key=self.api_key,
                base_url=base_url,
                timeout=timeout,
                max_retries=max_retries,
                rate_limit=rate_limit,
                use_jwt=use_jwt,
            )

    def __enter__(self) -> "DailyHFTDownloader":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying SDK client if created by this downloader."""
        if self._owns_client:
            self.client.__exit__(None, None, None)

    def _warn_unsupported_datasets(
        self, exchange: str, datasets: Sequence[str]
    ) -> None:
        try:
            info = self.client.get_exchange_info(exchange)
        except Exception:
            return
        supported = set(info.get("supported_data_types", ()))
        if not supported:
            return
        unsupported = [ds for ds in datasets if ds not in supported]
        if unsupported:
            logger.warning(
                "Exchange %s may not support dataset(s): %s (supported: %s)",
                exchange,
                ", ".join(unsupported),
                ", ".join(sorted(supported)),
            )

    def fetch_symbol_day_dataframes(
        self,
        symbol: str,
        day: DateLike,
        *,
        exchange: str = chd.exchanges.BINANCE_FUTURES,
        datasets: Sequence[str] = DEFAULT_DATASETS,
        max_workers: int = 10,
        clear_cache: bool = True,
    ) -> dict[str, pd.DataFrame]:
        """Fetch datasets directly into in-memory DataFrames via SDK ``get_*`` methods.

        Note:
            A single day of ``orderbook`` for highly liquid contracts such as
            ``BTCUSDT`` on ``binance_futures`` can exceed 200M rows (30+ GiB RAM
            in pandas). Prefer :meth:`download_symbol_day` with ``mode="bulk"``
            unless your host has ample memory or you exclude ``orderbook``.
        """
        date_str = normalize_date(day).isoformat()
        normalized_datasets = normalize_datasets(datasets)
        self._warn_unsupported_datasets(exchange, normalized_datasets)

        frames: dict[str, pd.DataFrame] = {}
        for dataset in normalized_datasets:
            method_name = DATASET_METHOD_MAP[dataset]
            fetcher = getattr(self.client, method_name)
            frames[dataset] = fetcher(
                symbol=symbol,
                exchange=exchange,
                start_date=date_str,
                end_date=date_str,
                max_workers=max_workers,
            )
            if clear_cache:
                self.client.clear_cache()
        return frames

    def download_symbol_day(
        self,
        symbol: str,
        day: DateLike,
        *,
        exchange: str = chd.exchanges.BINANCE_FUTURES,
        datasets: Sequence[str] = DEFAULT_DATASETS,
        output_dir: Union[str, Path] = Path("data"),
        mode: DownloadMode = "bulk",
        layout: BulkLayout = "hive",
        merge_daily: bool = False,
        remove_hourly: bool = False,
        overwrite: bool = False,
        max_workers: int = 16,
        transport: BulkTransport = "auto",
        continue_on_error: bool = True,
    ) -> SymbolDayDownloadResult:
        """Download all requested datasets for a single symbol on a single UTC day."""
        batch_res = self.download_batch(
            symbols=[symbol],
            start_date=day,
            end_date=day,
            exchange=exchange,
            datasets=datasets,
            output_dir=output_dir,
            mode=mode,
            layout=layout,
            merge_daily=merge_daily,
            remove_hourly=remove_hourly,
            overwrite=overwrite,
            max_workers=max_workers,
            transport=transport,
            continue_on_error=continue_on_error,
        )
        return batch_res.results[0]

    def download_batch(
        self,
        symbols: Sequence[str],
        start_date: Optional[DateLike] = None,
        end_date: Optional[DateLike] = None,
        *,
        dates: Optional[Sequence[DateLike]] = None,
        exchange: str = chd.exchanges.BINANCE_FUTURES,
        datasets: Sequence[str] = DEFAULT_DATASETS,
        output_dir: Union[str, Path] = Path("data"),
        mode: DownloadMode = "bulk",
        layout: BulkLayout = "hive",
        merge_daily: bool = False,
        remove_hourly: bool = False,
        overwrite: bool = False,
        max_workers: int = 16,
        transport: BulkTransport = "auto",
        continue_on_error: bool = True,
        summary_json: Optional[Union[str, Path]] = None,
    ) -> BatchDownloadResult:
        """Download datasets across any list of symbols and date range (or date list)."""
        if mode not in ("bulk", "dataframe"):
            raise ValueError(f"mode must be 'bulk' or 'dataframe', got {mode!r}")

        cleaned_symbols = _normalize_symbols(symbols)
        date_strings = _normalize_date_list(start_date, end_date, dates)
        normalized_datasets = normalize_datasets(datasets)
        root = Path(output_dir).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)

        self._warn_unsupported_datasets(exchange, normalized_datasets)

        batch_start = time.monotonic()
        if mode == "bulk":
            day_results = self._run_bulk_batch(
                exchange=exchange,
                symbols=cleaned_symbols,
                date_strings=date_strings,
                datasets=normalized_datasets,
                output_dir=root,
                layout=layout,
                merge_daily=merge_daily,
                remove_hourly=remove_hourly,
                overwrite=overwrite,
                max_workers=max_workers,
                transport=transport,
                continue_on_error=continue_on_error,
            )
        else:
            day_results = self._run_dataframe_batch(
                exchange=exchange,
                symbols=cleaned_symbols,
                date_strings=date_strings,
                datasets=normalized_datasets,
                output_dir=root,
                overwrite=overwrite,
                max_workers=max_workers,
                continue_on_error=continue_on_error,
            )

        batch_result = BatchDownloadResult(
            exchange=exchange,
            symbols=cleaned_symbols,
            dates=date_strings,
            datasets=list(normalized_datasets),
            mode=mode,
            output_dir=root,
            results=day_results,
            elapsed_seconds=time.monotonic() - batch_start,
        )
        if summary_json is not None:
            batch_result.save_summary(summary_json)
        return batch_result

    def _run_bulk_batch(
        self,
        *,
        exchange: str,
        symbols: list[str],
        date_strings: list[str],
        datasets: Sequence[str],
        output_dir: Path,
        layout: BulkLayout,
        merge_daily: bool,
        remove_hourly: bool,
        overwrite: bool,
        max_workers: int,
        transport: BulkTransport,
        continue_on_error: bool,
    ) -> list[SymbolDayDownloadResult]:
        if overwrite:
            for symbol in symbols:
                for date_str in date_strings:
                    for dataset in datasets:
                        for existing in find_bulk_files(
                            output_dir, exchange, symbol, date_str, dataset, layout=layout
                        ):
                            existing.unlink(missing_ok=True)

        # Group contiguous dates so download_bulk reuses a single S3 credential
        # grant and thread pool across each contiguous span.
        spans = _group_contiguous_dates(date_strings)
        failures_by_bucket: dict[tuple[str, str, str], list[dict[str, str]]] = {}
        span_transports: dict[str, str] = {}
        span_elapsed: dict[str, float] = {}

        for span_start, span_end in spans:
            span_t0 = time.monotonic()
            bulk_res = self.client.download_bulk(
                exchange=exchange,
                data_type=list(datasets),
                start=span_start,
                end=span_end,
                symbols=symbols,
                dest=output_dir,
                layout=layout,
                decompress=True,
                max_workers=max_workers,
                confirm=True,
                transport=transport,
            )
            elapsed = time.monotonic() - span_t0
            span_days = iter_date_strings(span_start, span_end)
            per_item_elapsed = elapsed / max(1, len(span_days) * len(symbols))
            for day_str in span_days:
                span_transports[day_str] = bulk_res.transport
                span_elapsed[day_str] = per_item_elapsed

            for failed_entry in bulk_res.failed:
                key = failed_entry.get("key", "")
                parts = parse_object_key(key)
                if parts is not None:
                    bucket = (parts["symbol"], parts["date"], parts["data_type"])
                    failures_by_bucket.setdefault(bucket, []).append(failed_entry)
                else:
                    logger.warning("Unparsed failed bulk key: %s", failed_entry)

        results: list[SymbolDayDownloadResult] = []
        for symbol in symbols:
            for date_str in date_strings:
                day_t0 = time.monotonic()
                dataset_results: dict[str, DatasetDownloadResult] = {}

                for dataset in datasets:
                    ds_t0 = time.monotonic()
                    hourly_paths = find_bulk_files(
                        output_dir, exchange, symbol, date_str, dataset, layout=layout
                    )
                    failed_keys = failures_by_bucket.get((symbol, date_str, dataset), [])
                    merged_path: Optional[Path] = None
                    error_msg: Optional[str] = None

                    if merge_daily and hourly_paths:
                        target = daily_parquet_path(
                            output_dir, exchange, symbol, date_str, dataset
                        )
                        try:
                            merged_path = merge_hourly_parquet_files(
                                hourly_paths,
                                target,
                                dataset=dataset,
                                overwrite=overwrite,
                            )
                            if remove_hourly and not failed_keys:
                                for hp in hourly_paths:
                                    hp.unlink(missing_ok=True)
                                hourly_paths = []
                        except Exception as exc:
                            error_msg = f"merge failed: {exc}"
                            logger.error(
                                "Failed merging %s %s %s: %s",
                                symbol,
                                date_str,
                                dataset,
                                exc,
                            )
                            if not continue_on_error:
                                raise

                    inspect_paths = [merged_path] if merged_path is not None else hourly_paths
                    rows, size_bytes = inspect_parquet_files(inspect_paths)

                    if error_msg is not None:
                        status = "failed"
                    elif failed_keys and inspect_paths:
                        status = "partial"
                    elif failed_keys:
                        status = "failed"
                        error_msg = f"{len(failed_keys)} hourly file(s) failed"
                    elif not inspect_paths:
                        status = "empty"
                    else:
                        status = "ok"

                    dataset_results[dataset] = DatasetDownloadResult(
                        exchange=exchange,
                        symbol=symbol,
                        date=date_str,
                        dataset=dataset,
                        mode="bulk",
                        status=status,
                        files=len(inspect_paths),
                        rows=rows,
                        bytes_on_disk=size_bytes,
                        elapsed_seconds=time.monotonic() - ds_t0,
                        paths=hourly_paths,
                        merged_path=merged_path,
                        failed_keys=failed_keys,
                        error=error_msg,
                    )

                results.append(
                    SymbolDayDownloadResult(
                        exchange=exchange,
                        symbol=symbol,
                        date=date_str,
                        mode="bulk",
                        transport=span_transports.get(date_str),
                        datasets=dataset_results,
                        elapsed_seconds=span_elapsed.get(date_str, 0.0)
                        + (time.monotonic() - day_t0),
                    )
                )

        return results

    def _run_dataframe_batch(
        self,
        *,
        exchange: str,
        symbols: list[str],
        date_strings: list[str],
        datasets: Sequence[str],
        output_dir: Path,
        overwrite: bool,
        max_workers: int,
        continue_on_error: bool,
    ) -> list[SymbolDayDownloadResult]:
        results: list[SymbolDayDownloadResult] = []
        for symbol in symbols:
            for date_str in date_strings:
                day_t0 = time.monotonic()
                dataset_results: dict[str, DatasetDownloadResult] = {}

                for dataset in datasets:
                    ds_t0 = time.monotonic()
                    target = daily_parquet_path(
                        output_dir, exchange, symbol, date_str, dataset
                    )

                    if target.is_file() and not overwrite:
                        rows, size_bytes = inspect_parquet_files([target])
                        dataset_results[dataset] = DatasetDownloadResult(
                            exchange=exchange,
                            symbol=symbol,
                            date=date_str,
                            dataset=dataset,
                            mode="dataframe",
                            status="skipped",
                            files=1,
                            rows=rows,
                            bytes_on_disk=size_bytes,
                            elapsed_seconds=time.monotonic() - ds_t0,
                            paths=[target],
                            merged_path=target,
                        )
                        continue

                    try:
                        method_name = DATASET_METHOD_MAP[dataset]
                        fetcher = getattr(self.client, method_name)
                        df = fetcher(
                            symbol=symbol,
                            exchange=exchange,
                            start_date=date_str,
                            end_date=date_str,
                            max_workers=max_workers,
                        )

                        if df.empty and len(df.columns) == 0:
                            dataset_results[dataset] = DatasetDownloadResult(
                                exchange=exchange,
                                symbol=symbol,
                                date=date_str,
                                dataset=dataset,
                                mode="dataframe",
                                status="empty",
                                elapsed_seconds=time.monotonic() - ds_t0,
                            )
                        else:
                            target.parent.mkdir(parents=True, exist_ok=True)
                            tmp = target.with_name(target.name + ".tmp")
                            try:
                                df.to_parquet(tmp, index=False, compression="zstd")
                                os.replace(tmp, target)
                            except BaseException:
                                tmp.unlink(missing_ok=True)
                                raise

                            size_bytes = target.stat().st_size
                            dataset_results[dataset] = DatasetDownloadResult(
                                exchange=exchange,
                                symbol=symbol,
                                date=date_str,
                                dataset=dataset,
                                mode="dataframe",
                                status="ok",
                                files=1,
                                rows=len(df),
                                bytes_on_disk=size_bytes,
                                elapsed_seconds=time.monotonic() - ds_t0,
                                paths=[target],
                                merged_path=target,
                            )
                        del df
                    except AuthenticationError:
                        raise
                    except Exception as exc:
                        logger.error(
                            "Failed downloading %s %s %s (%s): %s",
                            exchange,
                            symbol,
                            date_str,
                            dataset,
                            exc,
                        )
                        if not continue_on_error:
                            raise
                        dataset_results[dataset] = DatasetDownloadResult(
                            exchange=exchange,
                            symbol=symbol,
                            date=date_str,
                            dataset=dataset,
                            mode="dataframe",
                            status="failed",
                            elapsed_seconds=time.monotonic() - ds_t0,
                            error=str(exc),
                        )
                    finally:
                        self.client.clear_cache()
                        gc.collect()

                results.append(
                    SymbolDayDownloadResult(
                        exchange=exchange,
                        symbol=symbol,
                        date=date_str,
                        mode="dataframe",
                        datasets=dataset_results,
                        elapsed_seconds=time.monotonic() - day_t0,
                    )
                )
        return results


def download_symbol_day(
    symbol: str,
    day: DateLike,
    *,
    exchange: str = chd.exchanges.BINANCE_FUTURES,
    datasets: Sequence[str] = DEFAULT_DATASETS,
    output_dir: Union[str, Path] = Path("data"),
    api_key: Optional[str] = None,
    mode: DownloadMode = "bulk",
    layout: BulkLayout = "hive",
    merge_daily: bool = False,
    remove_hourly: bool = False,
    overwrite: bool = False,
    max_workers: int = 16,
    transport: BulkTransport = "auto",
    continue_on_error: bool = True,
) -> SymbolDayDownloadResult:
    """Convenience function to download all datasets for one symbol on one UTC day."""
    with DailyHFTDownloader(api_key=api_key) as downloader:
        return downloader.download_symbol_day(
            symbol=symbol,
            day=day,
            exchange=exchange,
            datasets=datasets,
            output_dir=output_dir,
            mode=mode,
            layout=layout,
            merge_daily=merge_daily,
            remove_hourly=remove_hourly,
            overwrite=overwrite,
            max_workers=max_workers,
            transport=transport,
            continue_on_error=continue_on_error,
        )


def download_batch(
    symbols: Sequence[str],
    start_date: Optional[DateLike] = None,
    end_date: Optional[DateLike] = None,
    *,
    dates: Optional[Sequence[DateLike]] = None,
    exchange: str = chd.exchanges.BINANCE_FUTURES,
    datasets: Sequence[str] = DEFAULT_DATASETS,
    output_dir: Union[str, Path] = Path("data"),
    api_key: Optional[str] = None,
    mode: DownloadMode = "bulk",
    layout: BulkLayout = "hive",
    merge_daily: bool = False,
    remove_hourly: bool = False,
    overwrite: bool = False,
    max_workers: int = 16,
    transport: BulkTransport = "auto",
    continue_on_error: bool = True,
    summary_json: Optional[Union[str, Path]] = None,
) -> BatchDownloadResult:
    """Convenience function to batch download multiple symbols and dates."""
    with DailyHFTDownloader(api_key=api_key) as downloader:
        return downloader.download_batch(
            symbols=symbols,
            start_date=start_date,
            end_date=end_date,
            dates=dates,
            exchange=exchange,
            datasets=datasets,
            output_dir=output_dir,
            mode=mode,
            layout=layout,
            merge_daily=merge_daily,
            remove_hourly=remove_hourly,
            overwrite=overwrite,
            max_workers=max_workers,
            transport=transport,
            continue_on_error=continue_on_error,
            summary_json=summary_json,
        )


def fetch_symbol_day_dataframes(
    symbol: str,
    day: DateLike,
    *,
    exchange: str = chd.exchanges.BINANCE_FUTURES,
    datasets: Sequence[str] = DEFAULT_DATASETS,
    api_key: Optional[str] = None,
    max_workers: int = 10,
) -> dict[str, pd.DataFrame]:
    """Convenience function to fetch one symbol-day directly as pandas DataFrames."""
    with DailyHFTDownloader(api_key=api_key) as downloader:
        return downloader.fetch_symbol_day_dataframes(
            symbol=symbol,
            day=day,
            exchange=exchange,
            datasets=datasets,
            max_workers=max_workers,
        )
