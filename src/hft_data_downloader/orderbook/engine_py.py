"""Pure-Python reference orderbook replay engine (bit-for-bit spec with C++17 core)."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pyarrow as pa

from .config import (
    EVENT_SNAPSHOT,
    EVENT_UPDATE,
    INT64_NULL,
    SIDE_ASK,
    SIDE_BID,
    SIDE_NOOP,
    BookStatus,
    OrderbookBuildConfig,
    build_output_schema,
)
from .reader import RawOrderbookChunk
from .state import BookCheckpoint, EngineChunkMetrics


@dataclass
class GridBatchResult:
    """Columnar NumPy buffers emitted for a processed chunk or flush window."""

    timestamp_ms: np.ndarray  # int64 (K,)
    last_event_time: np.ndarray  # int64 (K,) with INT64_NULL for nulls
    last_received_time: np.ndarray  # int64 (K,) with INT64_NULL for nulls
    final_update_id: np.ndarray  # int64 (K,) with INT64_NULL for nulls
    book_status: np.ndarray  # int8 (K,)
    seconds_since_gap: np.ndarray  # float32 (K,) with NaN for nulls
    bid_prices: np.ndarray  # float64 (K, depth) with NaN for nulls
    bid_qtys: np.ndarray  # float64 (K, depth) with NaN for nulls
    ask_prices: np.ndarray  # float64 (K, depth) with NaN for nulls
    ask_qtys: np.ndarray  # float64 (K, depth) with NaN for nulls
    next_grid_ms: int
    metrics: EngineChunkMetrics

    @property
    def num_rows(self) -> int:
        return int(len(self.timestamp_ms))

    def to_arrow_table(self, depth: int) -> pa.Table:
        """Convert batch buffers into a PyArrow Table matching ``build_output_schema(depth)``."""
        schema = build_output_schema(depth)
        k = self.num_rows
        if k == 0:
            return schema.empty_table()

        arrays: list[pa.Array] = [
            pa.array(self.timestamp_ms, type=pa.int64()),
            pa.array(
                self.last_event_time,
                mask=(self.last_event_time == INT64_NULL),
                type=pa.int64(),
            ),
            pa.array(
                self.last_received_time,
                mask=(self.last_received_time == INT64_NULL),
                type=pa.int64(),
            ),
            pa.array(
                self.final_update_id,
                mask=(self.final_update_id == INT64_NULL),
                type=pa.int64(),
            ),
            pa.array(self.book_status, type=pa.int8()),
            pa.array(self.seconds_since_gap, type=pa.float32(), from_pandas=True),
        ]
        for i in range(depth):
            arrays.append(pa.array(self.bid_prices[:, i], type=pa.float64(), from_pandas=True))
        for i in range(depth):
            arrays.append(pa.array(self.bid_qtys[:, i], type=pa.float64(), from_pandas=True))
        for i in range(depth):
            arrays.append(pa.array(self.ask_prices[:, i], type=pa.float64(), from_pandas=True))
        for i in range(depth):
            arrays.append(pa.array(self.ask_qtys[:, i], type=pa.float64(), from_pandas=True))
        return pa.Table.from_arrays(arrays, schema=schema)


def allocate_grid_buffers(capacity: int, depth: int) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Pre-allocate C-contiguous output buffers for up to ``capacity`` sampled rows."""
    cap = max(0, int(capacity))
    timestamp_ms = np.empty(cap, dtype=np.int64)
    last_event_time = np.full(cap, INT64_NULL, dtype=np.int64)
    last_received_time = np.full(cap, INT64_NULL, dtype=np.int64)
    final_update_id = np.full(cap, INT64_NULL, dtype=np.int64)
    book_status = np.empty(cap, dtype=np.int8)
    seconds_since_gap = np.full(cap, np.nan, dtype=np.float32)
    bid_prices = np.full((cap, depth), np.nan, dtype=np.float64)
    bid_qtys = np.full((cap, depth), np.nan, dtype=np.float64)
    ask_prices = np.full((cap, depth), np.nan, dtype=np.float64)
    ask_qtys = np.full((cap, depth), np.nan, dtype=np.float64)
    return (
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
    )


def slice_grid_result(
    buffers: tuple[np.ndarray, ...],
    count: int,
    next_grid_ms: int,
    metrics: EngineChunkMetrics,
) -> GridBatchResult:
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
    return GridBatchResult(
        timestamp_ms=timestamp_ms[:count],
        last_event_time=last_event_time[:count],
        last_received_time=last_received_time[:count],
        final_update_id=final_update_id[:count],
        book_status=book_status[:count],
        seconds_since_gap=seconds_since_gap[:count],
        bid_prices=bid_prices[:count],
        bid_qtys=bid_qtys[:count],
        ask_prices=ask_prices[:count],
        ask_qtys=ask_qtys[:count],
        next_grid_ms=next_grid_ms,
        metrics=metrics,
    )


class PythonOrderbookEngine:
    """Reference pure-Python implementation of the L2 orderbook reconstruction state machine."""

    engine_name: str = "python"

    def __init__(self, config: OrderbookBuildConfig) -> None:
        self.config = config
        self._depth = config.depth
        self._freq_ms = config.freq_ms
        self._soft_gap_ms = config.soft_gap_ms
        self._soft_recovery_ms = config.soft_recovery_ms
        self._warmup_ms = config.warmup_ms
        self._stale_ms = config.stale_ms
        self._max_book_levels = config.max_book_levels
        self._reanchor_mode = config.reanchor_mode
        self._price_scale = config.price_scale
        self._inv_price_scale = 1.0 / float(config.price_scale)

        # Ordered maps: tick -> [qty, last_u], plus ascending sorted tick lists for O(1) BBO/Top-N
        self._bids: dict[int, list] = {}
        self._bid_keys: list[int] = []
        self._asks: dict[int, list] = {}
        self._ask_keys: list[int] = []

        self._has_state: bool = False
        self._last_applied_u: int = INT64_NULL
        self._last_event_time: int = INT64_NULL
        self._last_received_time: int = INT64_NULL
        self._base_status: int = int(BookStatus.WARMING_UP)
        self._last_gap_ts_ms: int = INT64_NULL
        self._recovery_start_ts_ms: int = INT64_NULL

    def close(self) -> None:
        pass

    def __enter__(self) -> "PythonOrderbookEngine":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _clear_book(self) -> None:
        self._bids.clear()
        self._bid_keys.clear()
        self._asks.clear()
        self._ask_keys.clear()

    def _set_bid(self, tick: int, qty: float, u: int) -> None:
        if qty <= 0.0:
            if tick in self._bids:
                del self._bids[tick]
                idx = bisect_left(self._bid_keys, tick)
                del self._bid_keys[idx]
        else:
            entry = self._bids.get(tick)
            if entry is None:
                self._bids[tick] = [qty, u]
                idx = bisect_left(self._bid_keys, tick)
                self._bid_keys.insert(idx, tick)
            else:
                entry[0] = qty
                entry[1] = u

    def _set_ask(self, tick: int, qty: float, u: int) -> None:
        if qty <= 0.0:
            if tick in self._asks:
                del self._asks[tick]
                idx = bisect_left(self._ask_keys, tick)
                del self._ask_keys[idx]
        else:
            entry = self._asks.get(tick)
            if entry is None:
                self._asks[tick] = [qty, u]
                idx = bisect_left(self._ask_keys, tick)
                self._ask_keys.insert(idx, tick)
            else:
                entry[0] = qty
                entry[1] = u

    def _sanitize_crossed_book(self) -> int:
        pruned = 0
        while self._bid_keys and self._ask_keys and self._bid_keys[-1] >= self._ask_keys[0]:
            b_tick = self._bid_keys[-1]
            a_tick = self._ask_keys[0]
            b_u = self._bids[b_tick][1]
            a_u = self._asks[a_tick][1]
            if b_u < a_u:
                del self._bids[b_tick]
                self._bid_keys.pop()
                pruned += 1
            elif a_u < b_u:
                del self._asks[a_tick]
                self._ask_keys.pop(0)
                pruned += 1
            else:
                del self._bids[b_tick]
                self._bid_keys.pop()
                del self._asks[a_tick]
                self._ask_keys.pop(0)
                pruned += 2
        return pruned

    def prune_far_levels(self) -> None:
        """Keep at most ``max_book_levels`` closest price levels on each side."""
        limit = self._max_book_levels
        if len(self._bid_keys) > limit:
            drop_count = len(self._bid_keys) - limit
            for tick in self._bid_keys[:drop_count]:
                del self._bids[tick]
            del self._bid_keys[:drop_count]
        if len(self._ask_keys) > limit:
            for tick in self._ask_keys[limit:]:
                del self._asks[tick]
            del self._ask_keys[limit:]

    def load_checkpoint(self, checkpoint: BookCheckpoint) -> None:
        """Restore exact engine state from a previously saved ``BookCheckpoint``."""
        if checkpoint.price_scale != self._price_scale:
            raise ValueError(
                f"Checkpoint price_scale ({checkpoint.price_scale}) != "
                f"engine price_scale ({self._price_scale})"
            )
        self._clear_book()
        self._has_state = bool(checkpoint.has_state)
        self._last_applied_u = int(checkpoint.last_applied_u)
        self._last_event_time = int(checkpoint.last_event_time)
        self._last_received_time = int(checkpoint.last_received_time)
        self._base_status = int(checkpoint.base_status)
        self._last_gap_ts_ms = int(checkpoint.last_gap_ts_ms)
        self._recovery_start_ts_ms = int(checkpoint.recovery_start_ts_ms)

        if len(checkpoint.bids_ticks) > 0:
            order = np.argsort(checkpoint.bids_ticks)
            bt = checkpoint.bids_ticks[order].tolist()
            bq = checkpoint.bids_qty[order].tolist()
            bu = checkpoint.bids_last_u[order].tolist()
            self._bid_keys = bt
            self._bids = {t: [q, u] for t, q, u in zip(bt, bq, bu)}

        if len(checkpoint.asks_ticks) > 0:
            order = np.argsort(checkpoint.asks_ticks)
            at = checkpoint.asks_ticks[order].tolist()
            aq = checkpoint.asks_qty[order].tolist()
            au = checkpoint.asks_last_u[order].tolist()
            self._ask_keys = at
            self._asks = {t: [q, u] for t, q, u in zip(at, aq, au)}

    def export_checkpoint(self, exchange: str, symbol: str, date_str: str) -> BookCheckpoint:
        """Export current full engine state into a serializable ``BookCheckpoint``."""
        self.prune_far_levels()
        n_b = len(self._bid_keys)
        n_a = len(self._ask_keys)

        bids_ticks = np.array(self._bid_keys, dtype=np.int64) if n_b else np.empty(0, dtype=np.int64)
        bids_qty = (
            np.array([self._bids[t][0] for t in self._bid_keys], dtype=np.float64)
            if n_b
            else np.empty(0, dtype=np.float64)
        )
        bids_last_u = (
            np.array([self._bids[t][1] for t in self._bid_keys], dtype=np.int64)
            if n_b
            else np.empty(0, dtype=np.int64)
        )

        asks_ticks = np.array(self._ask_keys, dtype=np.int64) if n_a else np.empty(0, dtype=np.int64)
        asks_qty = (
            np.array([self._asks[t][0] for t in self._ask_keys], dtype=np.float64)
            if n_a
            else np.empty(0, dtype=np.float64)
        )
        asks_last_u = (
            np.array([self._asks[t][1] for t in self._ask_keys], dtype=np.int64)
            if n_a
            else np.empty(0, dtype=np.int64)
        )

        return BookCheckpoint(
            exchange=exchange,
            symbol=symbol,
            date=date_str,
            price_scale=self._price_scale,
            has_state=self._has_state,
            last_applied_u=self._last_applied_u,
            last_event_time=self._last_event_time,
            last_received_time=self._last_received_time,
            base_status=self._base_status,
            last_gap_ts_ms=self._last_gap_ts_ms,
            recovery_start_ts_ms=self._recovery_start_ts_ms,
            bids_ticks=bids_ticks,
            bids_qty=bids_qty,
            bids_last_u=bids_last_u,
            asks_ticks=asks_ticks,
            asks_qty=asks_qty,
            asks_last_u=asks_last_u,
        )

    def _should_apply_snapshot(self) -> bool:
        if self._reanchor_mode == "always":
            return True
        if self._reanchor_mode == "on_gap":
            return (not self._has_state) or (self._base_status != int(BookStatus.OK_ANCHORED))
        return False

    def _emit_row(
        self,
        out_idx: int,
        grid_ts_ms: int,
        buffers: tuple[np.ndarray, ...],
    ) -> None:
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

        timestamp_ms[out_idx] = grid_ts_ms
        last_event_time[out_idx] = self._last_event_time
        last_received_time[out_idx] = self._last_received_time
        final_update_id[out_idx] = self._last_applied_u

        if not self._has_state:
            book_status[out_idx] = int(BookStatus.WARMING_UP)
        elif (grid_ts_ms - self._last_event_time) > self._stale_ms:
            book_status[out_idx] = int(BookStatus.STALE_NO_UPDATE)
        else:
            book_status[out_idx] = self._base_status

        if self._last_gap_ts_ms != INT64_NULL:
            diff_ms = grid_ts_ms - self._last_gap_ts_ms
            if diff_ms < 0:
                diff_ms = 0
            seconds_since_gap[out_idx] = np.float32(diff_ms / 1000.0)

        inv_scale = self._inv_price_scale
        depth = self._depth

        # Top-N bids (highest tick first)
        n_bids = len(self._bid_keys)
        k_bids = depth if n_bids >= depth else n_bids
        for k in range(k_bids):
            tick = self._bid_keys[n_bids - 1 - k]
            bid_prices[out_idx, k] = tick * inv_scale
            bid_qtys[out_idx, k] = self._bids[tick][0]

        # Top-N asks (lowest tick first)
        n_asks = len(self._ask_keys)
        k_asks = depth if n_asks >= depth else n_asks
        for k in range(k_asks):
            tick = self._ask_keys[k]
            ask_prices[out_idx, k] = tick * inv_scale
            ask_qtys[out_idx, k] = self._asks[tick][0]

    def _load_snapshot_rows(
        self,
        snap_u: int,
        row_indices: list[int],
        side_arr: np.ndarray,
        tick_arr: np.ndarray,
        qty_arr: np.ndarray,
    ) -> None:
        self._clear_book()
        bids_map: dict[int, list] = {}
        asks_map: dict[int, list] = {}
        for idx in row_indices:
            s = int(side_arr[idx])
            q = float(qty_arr[idx])
            if q <= 0.0:
                continue
            t = int(tick_arr[idx])
            if s == SIDE_BID:
                bids_map[t] = [q, snap_u]
            elif s == SIDE_ASK:
                asks_map[t] = [q, snap_u]
        self._bids = bids_map
        self._bid_keys = sorted(bids_map.keys())
        self._asks = asks_map
        self._ask_keys = sorted(asks_map.keys())

    def process_chunk(
        self,
        chunk: RawOrderbookChunk,
        *,
        next_grid_ms: int,
        grid_end_ms: int,
        event_cutoff_ms: Optional[int] = None,
    ) -> GridBatchResult:
        """Replay one raw chunk and emit sampled grid rows strictly before each event's ``event_time``."""
        metrics = EngineChunkMetrics(raw_rows=chunk.num_rows)
        if grid_end_ms <= next_grid_ms:
            max_rows = 0
        else:
            max_rows = (grid_end_ms - next_grid_ms + self._freq_ms - 1) // self._freq_ms

        buffers = allocate_grid_buffers(max_rows, self._depth)
        out_idx = 0
        cur_grid_ms = next_grid_ms

        if chunk.num_rows == 0:
            return slice_grid_result(buffers, 0, cur_grid_ms, metrics)

        rx_arr = chunk.received_time
        et_arr = chunk.event_time
        etype_arr = chunk.event_type
        first_u_arr = chunk.first_update_id
        final_u_arr = chunk.final_update_id
        prev_u_arr = chunk.prev_final_update_id
        last_u_arr = chunk.last_update_id
        side_arr = chunk.side
        tick_arr = chunk.price_ticks
        qty_arr = chunk.quantity

        n = chunk.num_rows
        cutoff = event_cutoff_ms if event_cutoff_ms is not None else INT64_NULL

        # 1. Partition chunk into sorted snapshot blocks and ordered atomic update events.
        snap_groups: dict[int, tuple[int, int, list[int]]] = {}
        # Update events: list of (u, U, pu, ev_t, min_rx_t, row_indices_or_span)
        # Fast path: contiguous runs of identical final_update_id
        update_events: list[tuple[int, int, int, int, int, int, int]] = []
        non_monotonic_updates = False
        prev_seen_u = INT64_NULL

        i = 0
        while i < n:
            et_code = int(etype_arr[i])
            if et_code == EVENT_SNAPSHOT:
                su = int(last_u_arr[i])
                if su == INT64_NULL:
                    su = int(final_u_arr[i])
                if su != INT64_NULL:
                    ev_t = int(et_arr[i])
                    rx_t = int(rx_arr[i])
                    grp = snap_groups.get(su)
                    if grp is None:
                        snap_groups[su] = (ev_t, rx_t, [i])
                    else:
                        prev_et, prev_rx, idxs = grp
                        idxs.append(i)
                        if rx_t < prev_rx:
                            snap_groups[su] = (prev_et, rx_t, idxs)
                i += 1
            else:
                u = int(final_u_arr[i])
                if u == INT64_NULL:
                    i += 1
                    continue
                start_i = i
                ev_t = int(et_arr[i])
                U = int(first_u_arr[i])
                pu = int(prev_u_arr[i])
                min_rx = int(rx_arr[i])
                i += 1
                while i < n and int(etype_arr[i]) == EVENT_UPDATE and int(final_u_arr[i]) == u:
                    rxt = int(rx_arr[i])
                    if rxt < min_rx:
                        min_rx = rxt
                    i += 1
                if prev_seen_u != INT64_NULL and u < prev_seen_u:
                    non_monotonic_updates = True
                prev_seen_u = u
                update_events.append((u, U, pu, ev_t, min_rx, start_i, i))

        # Sort snapshots ascending by snap_u
        sorted_snaps = sorted(snap_groups.items(), key=lambda kv: kv[0])
        metrics.snapshots_seen = len(sorted_snaps)

        # Handle rare non-monotonic / interleaved update blocks by merging & sorting by u
        if non_monotonic_updates and len(update_events) > 1:
            merged_updates: dict[int, tuple[int, int, int, int, list[int]]] = {}
            for u, U, pu, ev_t, min_rx, s_i, e_i in update_events:
                existing = merged_updates.get(u)
                if existing is None:
                    merged_updates[u] = (U, pu, ev_t, min_rx, list(range(s_i, e_i)))
                else:
                    oU, opu, oet, orx, oidxs = existing
                    oidxs.extend(range(s_i, e_i))
                    if min_rx < orx:
                        orx = min_rx
                    merged_updates[u] = (oU, opu, oet, orx, oidxs)
            ordered_update_items: list[tuple[int, int, int, int, int, object]] = [
                (u, v[0], v[1], v[2], v[3], v[4])
                for u, v in sorted(merged_updates.items(), key=lambda kv: kv[0])
            ]
        else:
            ordered_update_items = [
                (u, U, pu, ev_t, min_rx, (s_i, e_i))
                for u, U, pu, ev_t, min_rx, s_i, e_i in update_events
            ]

        snap_cursor = 0
        n_snaps = len(sorted_snaps)

        def emit_before(target_ms: int) -> None:
            nonlocal cur_grid_ms, out_idx
            while cur_grid_ms < grid_end_ms and cur_grid_ms < target_ms:
                self._emit_row(out_idx, cur_grid_ms, buffers)
                out_idx += 1
                cur_grid_ms += self._freq_ms

        def apply_standalone_snapshot(su: int, s_et: int, s_rx: int, s_rows: list[int]) -> None:
            emit_et = s_et
            if self._has_state and emit_et < self._last_event_time:
                emit_et = self._last_event_time
            emit_before(emit_et)
            self._load_snapshot_rows(su, s_rows, side_arr, tick_arr, qty_arr)
            metrics.crossed_pruned_levels += self._sanitize_crossed_book()
            self._has_state = True
            self._last_applied_u = su
            self._last_event_time = emit_et
            self._last_received_time = s_rx
            self._base_status = int(BookStatus.OK_ANCHORED)
            self._last_gap_ts_ms = INT64_NULL
            self._recovery_start_ts_ms = INT64_NULL
            metrics.snapshots_applied += 1

        # 2. Main sequence-ordered replay loop merging snapshots & atomic updates.
        for u, U, pu, ev_t, min_rx, row_ref in ordered_update_items:
            if cutoff != INT64_NULL and ev_t >= cutoff:
                continue
            if self._has_state and u <= self._last_applied_u:
                metrics.duplicate_or_stale_events += 1
                continue

            # Advance past already-superseded snapshots
            while snap_cursor < n_snaps and self._has_state and sorted_snaps[snap_cursor][0] <= self._last_applied_u:
                snap_cursor += 1

            # Check if any snapshot(s) have snap_u <= u
            latest_snap = None
            while snap_cursor < n_snaps and sorted_snaps[snap_cursor][0] <= u:
                cand_su, (cand_et, cand_rx, cand_rows) = sorted_snaps[snap_cursor]
                if cutoff == INT64_NULL or cand_et < cutoff:
                    latest_snap = (cand_su, cand_et, cand_rx, cand_rows)
                snap_cursor += 1

            just_bridged_snapshot = False
            if latest_snap is not None and self._should_apply_snapshot():
                su, s_et, s_rx, s_rows = latest_snap
                if pu != INT64_NULL:
                    lower_bound = pu
                elif U != INT64_NULL:
                    lower_bound = U
                else:
                    lower_bound = u

                if su >= lower_bound:
                    # Exact Binance Futures bridging: pu <= last_update_id <= u.
                    # Emit pre-event grid rows, anchor on snapshot, then apply straddling update.
                    emit_before(ev_t)
                    self._load_snapshot_rows(su, s_rows, side_arr, tick_arr, qty_arr)
                    self._has_state = True
                    self._last_applied_u = su
                    self._base_status = int(BookStatus.OK_ANCHORED)
                    self._last_gap_ts_ms = INT64_NULL
                    self._recovery_start_ts_ms = INT64_NULL
                    metrics.snapshots_applied += 1
                    just_bridged_snapshot = True
                else:
                    # Snapshot strictly precedes this update's pu (gap occurred after snapshot).
                    apply_standalone_snapshot(su, s_et, s_rx, s_rows)

            if not just_bridged_snapshot:
                emit_before(ev_t)

            # Sequence continuity & tiered gap handling
            if not self._has_state:
                self._has_state = True
                self._base_status = int(BookStatus.WARMING_UP)
                self._last_gap_ts_ms = ev_t
                self._recovery_start_ts_ms = ev_t
            elif not just_bridged_snapshot:
                if pu != INT64_NULL:
                    is_continuous = pu == self._last_applied_u
                elif U != INT64_NULL:
                    is_continuous = U <= self._last_applied_u + 1
                else:
                    is_continuous = True

                if not is_continuous:
                    dt = ev_t - self._last_event_time
                    self._last_gap_ts_ms = ev_t
                    self._recovery_start_ts_ms = ev_t
                    if (
                        0 <= dt <= self._soft_gap_ms
                        and self._base_status != int(BookStatus.WARMING_UP)
                    ):
                        self._base_status = int(BookStatus.SOFT_GAP_RECOVERING)
                        metrics.soft_gaps += 1
                    else:
                        self._clear_book()
                        self._base_status = int(BookStatus.WARMING_UP)
                        metrics.hard_resets += 1

            # Apply all level changes in this atomic update
            all_noop = True
            if isinstance(row_ref, tuple):
                s_i, e_i = row_ref
                for r in range(s_i, e_i):
                    s = int(side_arr[r])
                    if s == SIDE_NOOP:
                        continue
                    all_noop = False
                    t = int(tick_arr[r])
                    q = float(qty_arr[r])
                    if s == SIDE_BID:
                        self._set_bid(t, q, u)
                    elif s == SIDE_ASK:
                        self._set_ask(t, q, u)
            else:
                for r in row_ref:  # type: ignore[union-attr]
                    s = int(side_arr[r])
                    if s == SIDE_NOOP:
                        continue
                    all_noop = False
                    t = int(tick_arr[r])
                    q = float(qty_arr[r])
                    if s == SIDE_BID:
                        self._set_bid(t, q, u)
                    elif s == SIDE_ASK:
                        self._set_ask(t, q, u)

            if all_noop:
                metrics.noop_events += 1
            metrics.update_events += 1

            # Freshness-based crossed-book auto-sanitization
            metrics.crossed_pruned_levels += self._sanitize_crossed_book()

            # Advance clock & evaluate recovery transitions
            self._last_applied_u = u
            if self._last_event_time == INT64_NULL or ev_t > self._last_event_time:
                self._last_event_time = ev_t
            self._last_received_time = min_rx

            if self._base_status == int(BookStatus.SOFT_GAP_RECOVERING):
                if (
                    self._recovery_start_ts_ms != INT64_NULL
                    and (self._last_event_time - self._recovery_start_ts_ms) >= self._soft_recovery_ms
                    and len(self._bid_keys) >= self._depth
                    and len(self._ask_keys) >= self._depth
                ):
                    self._base_status = int(BookStatus.OK_CONTINUOUS)
                    self._recovery_start_ts_ms = INT64_NULL
            elif self._base_status == int(BookStatus.WARMING_UP):
                if (
                    self._recovery_start_ts_ms != INT64_NULL
                    and (self._last_event_time - self._recovery_start_ts_ms) >= self._warmup_ms
                    and len(self._bid_keys) >= self._depth
                    and len(self._ask_keys) >= self._depth
                ):
                    self._base_status = int(BookStatus.OK_CONTINUOUS)
                    self._recovery_start_ts_ms = INT64_NULL

        # 3. Handle any trailing snapshot(s) occurring after the last update in this chunk
        while snap_cursor < n_snaps:
            su, (s_et, s_rx, s_rows) = sorted_snaps[snap_cursor]
            snap_cursor += 1
            if cutoff != INT64_NULL and s_et >= cutoff:
                continue
            if self._has_state and su <= self._last_applied_u:
                continue
            if self._should_apply_snapshot():
                apply_standalone_snapshot(su, s_et, s_rx, s_rows)

        # Bound memory once per chunk
        self.prune_far_levels()
        metrics.emitted_rows = out_idx
        return slice_grid_result(buffers, out_idx, cur_grid_ms, metrics)

    def flush_grid_until(
        self,
        *,
        next_grid_ms: int,
        grid_end_ms: int,
    ) -> GridBatchResult:
        """Emit all remaining grid points ``next_grid_ms <= t < grid_end_ms`` at end of UTC day."""
        metrics = EngineChunkMetrics()
        if grid_end_ms <= next_grid_ms:
            buffers = allocate_grid_buffers(0, self._depth)
            return slice_grid_result(buffers, 0, next_grid_ms, metrics)

        count = (grid_end_ms - next_grid_ms + self._freq_ms - 1) // self._freq_ms
        buffers = allocate_grid_buffers(count, self._depth)
        cur_grid_ms = next_grid_ms
        for out_idx in range(count):
            self._emit_row(out_idx, cur_grid_ms, buffers)
            cur_grid_ms += self._freq_ms

        metrics.emitted_rows = count
        return slice_grid_result(buffers, count, cur_grid_ms, metrics)
