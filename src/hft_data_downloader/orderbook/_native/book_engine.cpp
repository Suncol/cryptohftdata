// High-performance C++17 L2 orderbook reconstruction engine.
// Implements the exact same state-machine specification as engine_py.py.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <unordered_map>
#include <vector>

namespace {

constexpr int64_t kInt64Null = std::numeric_limits<int64_t>::min();

constexpr uint8_t kSideBid = 0;
constexpr uint8_t kSideAsk = 1;
constexpr uint8_t kSideNoop = 2;

constexpr uint8_t kEventUpdate = 0;
constexpr uint8_t kEventSnapshot = 1;

constexpr int8_t kStatusOkAnchored = 0;
constexpr int8_t kStatusOkContinuous = 1;
constexpr int8_t kStatusSoftGapRecovering = 2;
constexpr int8_t kStatusWarmingUp = 3;
constexpr int8_t kStatusStaleNoUpdate = 4;

constexpr int32_t kReanchorAlways = 0;
constexpr int32_t kReanchorOnGap = 1;
constexpr int32_t kReanchorNever = 2;

struct Level {
    double qty;
    int64_t last_u;
};

struct SnapshotBlock {
    int64_t snap_u;
    int64_t event_time;
    int64_t min_rx_time;
    std::vector<int64_t> rows;
};

struct UpdateEvent {
    int64_t u;
    int64_t first_u;
    int64_t prev_u;
    int64_t event_time;
    int64_t min_rx_time;
    int64_t start_idx;
    int64_t end_idx;
    std::vector<int64_t> extra_rows;  // Non-empty only in rare non-monotonic fallback
};

struct EngineConfig {
    int32_t depth;
    int64_t freq_ms;
    int64_t soft_gap_ms;
    int64_t soft_recovery_ms;
    int64_t warmup_ms;
    int64_t stale_ms;
    int32_t max_book_levels;
    int32_t reanchor_mode;
    int64_t price_scale;
};

struct ChunkMetricsC {
    int64_t raw_rows;
    int64_t update_events;
    int64_t duplicate_or_stale_events;
    int64_t snapshots_seen;
    int64_t snapshots_applied;
    int64_t noop_events;
    int64_t soft_gaps;
    int64_t hard_resets;
    int64_t crossed_pruned_levels;
    int64_t emitted_rows;
};

struct EngineStateMetaC {
    int8_t has_state;
    int8_t base_status;
    int64_t last_applied_u;
    int64_t last_event_time;
    int64_t last_received_time;
    int64_t last_gap_ts_ms;
    int64_t recovery_start_ts_ms;
    int64_t num_bids;
    int64_t num_asks;
};

class BookEngine {
public:
    explicit BookEngine(const EngineConfig& cfg)
        : cfg_(cfg), inv_price_scale_(1.0 / static_cast<double>(cfg.price_scale)) {}

    void clear_book() {
        bids_.clear();
        asks_.clear();
    }

    void load_state(
        const EngineStateMetaC& meta,
        const int64_t* bids_ticks,
        const double* bids_qty,
        const int64_t* bids_last_u,
        int64_t n_bids,
        const int64_t* asks_ticks,
        const double* asks_qty,
        const int64_t* asks_last_u,
        int64_t n_asks) {
        clear_book();
        has_state_ = (meta.has_state != 0);
        base_status_ = meta.base_status;
        last_applied_u_ = meta.last_applied_u;
        last_event_time_ = meta.last_event_time;
        last_received_time_ = meta.last_received_time;
        last_gap_ts_ms_ = meta.last_gap_ts_ms;
        recovery_start_ts_ms_ = meta.recovery_start_ts_ms;

        for (int64_t i = 0; i < n_bids; ++i) {
            bids_[bids_ticks[i]] = Level{bids_qty[i], bids_last_u[i]};
        }
        for (int64_t i = 0; i < n_asks; ++i) {
            asks_[asks_ticks[i]] = Level{asks_qty[i], asks_last_u[i]};
        }
    }

    void get_state_meta(EngineStateMetaC* out) {
        prune_far_levels();
        out->has_state = has_state_ ? 1 : 0;
        out->base_status = base_status_;
        out->last_applied_u = last_applied_u_;
        out->last_event_time = last_event_time_;
        out->last_received_time = last_received_time_;
        out->last_gap_ts_ms = last_gap_ts_ms_;
        out->recovery_start_ts_ms = recovery_start_ts_ms_;
        out->num_bids = static_cast<int64_t>(bids_.size());
        out->num_asks = static_cast<int64_t>(asks_.size());
    }

    void export_levels(
        int64_t* bids_ticks,
        double* bids_qty,
        int64_t* bids_last_u,
        int64_t* asks_ticks,
        double* asks_qty,
        int64_t* asks_last_u) const {
        int64_t i = 0;
        for (const auto& kv : bids_) {
            bids_ticks[i] = kv.first;
            bids_qty[i] = kv.second.qty;
            bids_last_u[i] = kv.second.last_u;
            ++i;
        }
        i = 0;
        for (const auto& kv : asks_) {
            asks_ticks[i] = kv.first;
            asks_qty[i] = kv.second.qty;
            asks_last_u[i] = kv.second.last_u;
            ++i;
        }
    }

    void prune_far_levels() {
        const size_t limit = static_cast<size_t>(cfg_.max_book_levels);
        if (bids_.size() > limit) {
            size_t drop = bids_.size() - limit;
            auto it = bids_.begin();
            for (size_t k = 0; k < drop; ++k) {
                it = bids_.erase(it);
            }
        }
        if (asks_.size() > limit) {
            auto it = asks_.begin();
            std::advance(it, static_cast<std::ptrdiff_t>(limit));
            asks_.erase(it, asks_.end());
        }
    }

    int64_t flush_grid_until(
        int64_t next_grid_ms,
        int64_t grid_end_ms,
        int64_t out_capacity,
        int64_t* out_ts_ms,
        int64_t* out_last_et,
        int64_t* out_last_rx,
        int64_t* out_final_u,
        int8_t* out_status,
        float* out_sec_since_gap,
        double* out_bid_prices,
        double* out_bid_qtys,
        double* out_ask_prices,
        double* out_ask_qtys,
        int64_t* out_next_grid_ms,
        ChunkMetricsC* metrics) {
        *metrics = ChunkMetricsC{};
        int64_t cur_grid_ms = next_grid_ms;
        int64_t out_idx = 0;
        while (cur_grid_ms < grid_end_ms && out_idx < out_capacity) {
            emit_row(
                out_idx,
                cur_grid_ms,
                out_ts_ms,
                out_last_et,
                out_last_rx,
                out_final_u,
                out_status,
                out_sec_since_gap,
                out_bid_prices,
                out_bid_qtys,
                out_ask_prices,
                out_ask_qtys);
            ++out_idx;
            cur_grid_ms += cfg_.freq_ms;
        }
        *out_next_grid_ms = cur_grid_ms;
        metrics->emitted_rows = out_idx;
        return out_idx;
    }

    int64_t process_chunk(
        int64_t n_rows,
        const int64_t* rx_arr,
        const int64_t* et_arr,
        const uint8_t* etype_arr,
        const int64_t* first_u_arr,
        const int64_t* final_u_arr,
        const int64_t* prev_u_arr,
        const int64_t* last_u_arr,
        const uint8_t* side_arr,
        const int64_t* tick_arr,
        const double* qty_arr,
        int64_t next_grid_ms,
        int64_t grid_end_ms,
        int64_t event_cutoff_ms,
        int64_t out_capacity,
        int64_t* out_ts_ms,
        int64_t* out_last_et,
        int64_t* out_last_rx,
        int64_t* out_final_u,
        int8_t* out_status,
        float* out_sec_since_gap,
        double* out_bid_prices,
        double* out_bid_qtys,
        double* out_ask_prices,
        double* out_ask_qtys,
        int64_t* out_next_grid_ms,
        ChunkMetricsC* metrics) {
        *metrics = ChunkMetricsC{};
        metrics->raw_rows = n_rows;

        int64_t cur_grid_ms = next_grid_ms;
        int64_t out_idx = 0;

        if (n_rows <= 0) {
            *out_next_grid_ms = cur_grid_ms;
            return 0;
        }

        // 1. Separate snapshots and atomic update events
        std::unordered_map<int64_t, size_t> snap_pos;
        std::vector<SnapshotBlock> snapshots;
        std::vector<UpdateEvent> updates;
        updates.reserve(static_cast<size_t>(n_rows / 40 + 16));

        bool non_monotonic_updates = false;
        int64_t prev_seen_u = kInt64Null;

        int64_t i = 0;
        while (i < n_rows) {
            if (etype_arr[i] == kEventSnapshot) {
                int64_t su = last_u_arr[i];
                if (su == kInt64Null) {
                    su = final_u_arr[i];
                }
                if (su != kInt64Null) {
                    auto it = snap_pos.find(su);
                    if (it == snap_pos.end()) {
                        snap_pos[su] = snapshots.size();
                        SnapshotBlock blk;
                        blk.snap_u = su;
                        blk.event_time = et_arr[i];
                        blk.min_rx_time = rx_arr[i];
                        blk.rows.reserve(1024);
                        blk.rows.push_back(i);
                        snapshots.push_back(std::move(blk));
                    } else {
                        SnapshotBlock& blk = snapshots[it->second];
                        blk.rows.push_back(i);
                        if (rx_arr[i] < blk.min_rx_time) {
                            blk.min_rx_time = rx_arr[i];
                        }
                    }
                }
                ++i;
            } else {
                const int64_t u = final_u_arr[i];
                if (u == kInt64Null) {
                    ++i;
                    continue;
                }
                const int64_t start_i = i;
                const int64_t ev_t = et_arr[i];
                const int64_t first_u = first_u_arr[i];
                const int64_t prev_u = prev_u_arr[i];
                int64_t min_rx = rx_arr[i];
                ++i;
                while (i < n_rows && etype_arr[i] == kEventUpdate && final_u_arr[i] == u) {
                    if (rx_arr[i] < min_rx) {
                        min_rx = rx_arr[i];
                    }
                    ++i;
                }
                if (prev_seen_u != kInt64Null && u < prev_seen_u) {
                    non_monotonic_updates = true;
                }
                prev_seen_u = u;
                UpdateEvent ev;
                ev.u = u;
                ev.first_u = first_u;
                ev.prev_u = prev_u;
                ev.event_time = ev_t;
                ev.min_rx_time = min_rx;
                ev.start_idx = start_i;
                ev.end_idx = i;
                updates.push_back(std::move(ev));
            }
        }

        std::sort(
            snapshots.begin(),
            snapshots.end(),
            [](const SnapshotBlock& a, const SnapshotBlock& b) { return a.snap_u < b.snap_u; });
        metrics->snapshots_seen = static_cast<int64_t>(snapshots.size());

        // Rare fallback: merge and sort non-monotonic update blocks by final_update_id
        if (non_monotonic_updates && updates.size() > 1) {
            std::unordered_map<int64_t, size_t> upd_pos;
            std::vector<UpdateEvent> merged;
            merged.reserve(updates.size());
            for (const auto& ev : updates) {
                auto it = upd_pos.find(ev.u);
                if (it == upd_pos.end()) {
                    upd_pos[ev.u] = merged.size();
                    UpdateEvent copy = ev;
                    copy.extra_rows.reserve(static_cast<size_t>(ev.end_idx - ev.start_idx));
                    for (int64_t r = ev.start_idx; r < ev.end_idx; ++r) {
                        copy.extra_rows.push_back(r);
                    }
                    merged.push_back(std::move(copy));
                } else {
                    UpdateEvent& dst = merged[it->second];
                    if (ev.min_rx_time < dst.min_rx_time) {
                        dst.min_rx_time = ev.min_rx_time;
                    }
                    for (int64_t r = ev.start_idx; r < ev.end_idx; ++r) {
                        dst.extra_rows.push_back(r);
                    }
                }
            }
            std::sort(
                merged.begin(),
                merged.end(),
                [](const UpdateEvent& a, const UpdateEvent& b) { return a.u < b.u; });
            updates = std::move(merged);
        }

        auto emit_before = [&](int64_t target_ms) {
            while (cur_grid_ms < grid_end_ms && cur_grid_ms < target_ms && out_idx < out_capacity) {
                emit_row(
                    out_idx,
                    cur_grid_ms,
                    out_ts_ms,
                    out_last_et,
                    out_last_rx,
                    out_final_u,
                    out_status,
                    out_sec_since_gap,
                    out_bid_prices,
                    out_bid_qtys,
                    out_ask_prices,
                    out_ask_qtys);
                ++out_idx;
                cur_grid_ms += cfg_.freq_ms;
            }
        };

        auto load_snapshot_rows = [&](const SnapshotBlock& blk) {
            clear_book();
            for (int64_t r : blk.rows) {
                const double q = qty_arr[r];
                if (q <= 0.0) {
                    continue;
                }
                const uint8_t s = side_arr[r];
                const int64_t t = tick_arr[r];
                if (s == kSideBid) {
                    bids_[t] = Level{q, blk.snap_u};
                } else if (s == kSideAsk) {
                    asks_[t] = Level{q, blk.snap_u};
                }
            }
        };

        auto apply_standalone_snapshot = [&](const SnapshotBlock& blk) {
            int64_t emit_et = blk.event_time;
            if (has_state_ && emit_et < last_event_time_) {
                emit_et = last_event_time_;
            }
            emit_before(emit_et);
            load_snapshot_rows(blk);
            metrics->crossed_pruned_levels += sanitize_crossed_book();
            has_state_ = true;
            last_applied_u_ = blk.snap_u;
            last_event_time_ = emit_et;
            last_received_time_ = blk.min_rx_time;
            base_status_ = kStatusOkAnchored;
            last_gap_ts_ms_ = kInt64Null;
            recovery_start_ts_ms_ = kInt64Null;
            metrics->snapshots_applied += 1;
        };

        // 2. Main sequence-ordered replay loop
        size_t snap_cursor = 0;
        const size_t n_snaps = snapshots.size();

        for (const auto& ev : updates) {
            if (event_cutoff_ms != kInt64Null && ev.event_time >= event_cutoff_ms) {
                continue;
            }
            if (has_state_ && ev.u <= last_applied_u_) {
                metrics->duplicate_or_stale_events += 1;
                continue;
            }

            while (snap_cursor < n_snaps && has_state_ &&
                   snapshots[snap_cursor].snap_u <= last_applied_u_) {
                ++snap_cursor;
            }

            const SnapshotBlock* latest_snap = nullptr;
            while (snap_cursor < n_snaps && snapshots[snap_cursor].snap_u <= ev.u) {
                if (event_cutoff_ms == kInt64Null ||
                    snapshots[snap_cursor].event_time < event_cutoff_ms) {
                    latest_snap = &snapshots[snap_cursor];
                }
                ++snap_cursor;
            }

            bool just_bridged_snapshot = false;
            if (latest_snap != nullptr && should_apply_snapshot()) {
                int64_t lower_bound = ev.u;
                if (ev.prev_u != kInt64Null) {
                    lower_bound = ev.prev_u;
                } else if (ev.first_u != kInt64Null) {
                    lower_bound = ev.first_u;
                }

                if (latest_snap->snap_u >= lower_bound) {
                    emit_before(ev.event_time);
                    load_snapshot_rows(*latest_snap);
                    has_state_ = true;
                    last_applied_u_ = latest_snap->snap_u;
                    base_status_ = kStatusOkAnchored;
                    last_gap_ts_ms_ = kInt64Null;
                    recovery_start_ts_ms_ = kInt64Null;
                    metrics->snapshots_applied += 1;
                    just_bridged_snapshot = true;
                } else {
                    apply_standalone_snapshot(*latest_snap);
                }
            }

            if (!just_bridged_snapshot) {
                emit_before(ev.event_time);
            }

            // Sequence continuity & tiered gap handling
            if (!has_state_) {
                has_state_ = true;
                base_status_ = kStatusWarmingUp;
                last_gap_ts_ms_ = ev.event_time;
                recovery_start_ts_ms_ = ev.event_time;
            } else if (!just_bridged_snapshot) {
                bool is_continuous = true;
                if (ev.prev_u != kInt64Null) {
                    is_continuous = (ev.prev_u == last_applied_u_);
                } else if (ev.first_u != kInt64Null) {
                    is_continuous = (ev.first_u <= last_applied_u_ + 1);
                }

                if (!is_continuous) {
                    const int64_t dt = ev.event_time - last_event_time_;
                    last_gap_ts_ms_ = ev.event_time;
                    recovery_start_ts_ms_ = ev.event_time;
                    if (dt >= 0 && dt <= cfg_.soft_gap_ms && base_status_ != kStatusWarmingUp) {
                        base_status_ = kStatusSoftGapRecovering;
                        metrics->soft_gaps += 1;
                    } else {
                        clear_book();
                        base_status_ = kStatusWarmingUp;
                        metrics->hard_resets += 1;
                    }
                }
            }

            // Apply all level mutations for this atomic update
            bool all_noop = true;
            auto apply_row = [&](int64_t r) {
                const uint8_t s = side_arr[r];
                if (s == kSideNoop) {
                    return;
                }
                all_noop = false;
                const int64_t t = tick_arr[r];
                const double q = qty_arr[r];
                if (s == kSideBid) {
                    if (q <= 0.0) {
                        bids_.erase(t);
                    } else {
                        bids_[t] = Level{q, ev.u};
                    }
                } else if (s == kSideAsk) {
                    if (q <= 0.0) {
                        asks_.erase(t);
                    } else {
                        asks_[t] = Level{q, ev.u};
                    }
                }
            };

            if (ev.extra_rows.empty()) {
                for (int64_t r = ev.start_idx; r < ev.end_idx; ++r) {
                    apply_row(r);
                }
            } else {
                for (int64_t r : ev.extra_rows) {
                    apply_row(r);
                }
            }

            if (all_noop) {
                metrics->noop_events += 1;
            }
            metrics->update_events += 1;

            metrics->crossed_pruned_levels += sanitize_crossed_book();

            last_applied_u_ = ev.u;
            if (last_event_time_ == kInt64Null || ev.event_time > last_event_time_) {
                last_event_time_ = ev.event_time;
            }
            last_received_time_ = ev.min_rx_time;

            const size_t req_depth = static_cast<size_t>(cfg_.depth);
            if (base_status_ == kStatusSoftGapRecovering) {
                if (recovery_start_ts_ms_ != kInt64Null &&
                    (last_event_time_ - recovery_start_ts_ms_) >= cfg_.soft_recovery_ms &&
                    bids_.size() >= req_depth && asks_.size() >= req_depth) {
                    base_status_ = kStatusOkContinuous;
                    recovery_start_ts_ms_ = kInt64Null;
                }
            } else if (base_status_ == kStatusWarmingUp) {
                if (recovery_start_ts_ms_ != kInt64Null &&
                    (last_event_time_ - recovery_start_ts_ms_) >= cfg_.warmup_ms &&
                    bids_.size() >= req_depth && asks_.size() >= req_depth) {
                    base_status_ = kStatusOkContinuous;
                    recovery_start_ts_ms_ = kInt64Null;
                }
            }
        }

        // 3. Apply any trailing snapshots occurring after the last update in this chunk
        while (snap_cursor < n_snaps) {
            const SnapshotBlock& blk = snapshots[snap_cursor];
            ++snap_cursor;
            if (event_cutoff_ms != kInt64Null && blk.event_time >= event_cutoff_ms) {
                continue;
            }
            if (has_state_ && blk.snap_u <= last_applied_u_) {
                continue;
            }
            if (should_apply_snapshot()) {
                apply_standalone_snapshot(blk);
            }
        }

        prune_far_levels();
        *out_next_grid_ms = cur_grid_ms;
        metrics->emitted_rows = out_idx;
        return out_idx;
    }

private:
    bool should_apply_snapshot() const {
        if (cfg_.reanchor_mode == kReanchorAlways) {
            return true;
        }
        if (cfg_.reanchor_mode == kReanchorOnGap) {
            return (!has_state_) || (base_status_ != kStatusOkAnchored);
        }
        return false;
    }

    int64_t sanitize_crossed_book() {
        int64_t pruned = 0;
        while (!bids_.empty() && !asks_.empty()) {
            auto b_it = std::prev(bids_.end());
            auto a_it = asks_.begin();
            if (b_it->first < a_it->first) {
                break;
            }
            if (b_it->second.last_u < a_it->second.last_u) {
                bids_.erase(b_it);
                pruned += 1;
            } else if (a_it->second.last_u < b_it->second.last_u) {
                asks_.erase(a_it);
                pruned += 1;
            } else {
                bids_.erase(b_it);
                asks_.erase(a_it);
                pruned += 2;
            }
        }
        return pruned;
    }

    void emit_row(
        int64_t out_idx,
        int64_t grid_ts_ms,
        int64_t* out_ts_ms,
        int64_t* out_last_et,
        int64_t* out_last_rx,
        int64_t* out_final_u,
        int8_t* out_status,
        float* out_sec_since_gap,
        double* out_bid_prices,
        double* out_bid_qtys,
        double* out_ask_prices,
        double* out_ask_qtys) const {
        out_ts_ms[out_idx] = grid_ts_ms;
        out_last_et[out_idx] = last_event_time_;
        out_last_rx[out_idx] = last_received_time_;
        out_final_u[out_idx] = last_applied_u_;

        if (!has_state_) {
            out_status[out_idx] = kStatusWarmingUp;
        } else if ((grid_ts_ms - last_event_time_) > cfg_.stale_ms) {
            out_status[out_idx] = kStatusStaleNoUpdate;
        } else {
            out_status[out_idx] = base_status_;
        }

        if (last_gap_ts_ms_ != kInt64Null) {
            int64_t diff_ms = grid_ts_ms - last_gap_ts_ms_;
            if (diff_ms < 0) {
                diff_ms = 0;
            }
            out_sec_since_gap[out_idx] = static_cast<float>(static_cast<double>(diff_ms) / 1000.0);
        }

        const int64_t depth = static_cast<int64_t>(cfg_.depth);
        const int64_t row_offset = out_idx * depth;

        int64_t k = 0;
        for (auto it = bids_.rbegin(); it != bids_.rend() && k < depth; ++it, ++k) {
            out_bid_prices[row_offset + k] = static_cast<double>(it->first) * inv_price_scale_;
            out_bid_qtys[row_offset + k] = it->second.qty;
        }

        k = 0;
        for (auto it = asks_.begin(); it != asks_.end() && k < depth; ++it, ++k) {
            out_ask_prices[row_offset + k] = static_cast<double>(it->first) * inv_price_scale_;
            out_ask_qtys[row_offset + k] = it->second.qty;
        }
    }

    EngineConfig cfg_;
    double inv_price_scale_;

    std::map<int64_t, Level> bids_;
    std::map<int64_t, Level> asks_;

    bool has_state_ = false;
    int64_t last_applied_u_ = kInt64Null;
    int64_t last_event_time_ = kInt64Null;
    int64_t last_received_time_ = kInt64Null;
    int8_t base_status_ = kStatusWarmingUp;
    int64_t last_gap_ts_ms_ = kInt64Null;
    int64_t recovery_start_ts_ms_ = kInt64Null;
};

}  // namespace

extern "C" {

void* book_create(
    int32_t depth,
    int64_t freq_ms,
    int64_t soft_gap_ms,
    int64_t soft_recovery_ms,
    int64_t warmup_ms,
    int64_t stale_ms,
    int32_t max_book_levels,
    int32_t reanchor_mode,
    int64_t price_scale) {
    EngineConfig cfg{
        depth,
        freq_ms,
        soft_gap_ms,
        soft_recovery_ms,
        warmup_ms,
        stale_ms,
        max_book_levels,
        reanchor_mode,
        price_scale,
    };
    return new BookEngine(cfg);
}

void book_destroy(void* handle) {
    delete static_cast<BookEngine*>(handle);
}

void book_load_state(
    void* handle,
    const EngineStateMetaC* meta,
    const int64_t* bids_ticks,
    const double* bids_qty,
    const int64_t* bids_last_u,
    int64_t n_bids,
    const int64_t* asks_ticks,
    const double* asks_qty,
    const int64_t* asks_last_u,
    int64_t n_asks) {
    auto* eng = static_cast<BookEngine*>(handle);
    eng->load_state(
        *meta,
        bids_ticks,
        bids_qty,
        bids_last_u,
        n_bids,
        asks_ticks,
        asks_qty,
        asks_last_u,
        n_asks);
}

void book_get_state_meta(void* handle, EngineStateMetaC* out_meta) {
    auto* eng = static_cast<BookEngine*>(handle);
    eng->get_state_meta(out_meta);
}

void book_export_levels(
    void* handle,
    int64_t* bids_ticks,
    double* bids_qty,
    int64_t* bids_last_u,
    int64_t* asks_ticks,
    double* asks_qty,
    int64_t* asks_last_u) {
    auto* eng = static_cast<BookEngine*>(handle);
    eng->export_levels(bids_ticks, bids_qty, bids_last_u, asks_ticks, asks_qty, asks_last_u);
}

int64_t book_process_chunk(
    void* handle,
    int64_t n_rows,
    const int64_t* rx_arr,
    const int64_t* et_arr,
    const uint8_t* etype_arr,
    const int64_t* first_u_arr,
    const int64_t* final_u_arr,
    const int64_t* prev_u_arr,
    const int64_t* last_u_arr,
    const uint8_t* side_arr,
    const int64_t* tick_arr,
    const double* qty_arr,
    int64_t next_grid_ms,
    int64_t grid_end_ms,
    int64_t event_cutoff_ms,
    int64_t out_capacity,
    int64_t* out_ts_ms,
    int64_t* out_last_et,
    int64_t* out_last_rx,
    int64_t* out_final_u,
    int8_t* out_status,
    float* out_sec_since_gap,
    double* out_bid_prices,
    double* out_bid_qtys,
    double* out_ask_prices,
    double* out_ask_qtys,
    int64_t* out_next_grid_ms,
    ChunkMetricsC* out_metrics) {
    auto* eng = static_cast<BookEngine*>(handle);
    return eng->process_chunk(
        n_rows,
        rx_arr,
        et_arr,
        etype_arr,
        first_u_arr,
        final_u_arr,
        prev_u_arr,
        last_u_arr,
        side_arr,
        tick_arr,
        qty_arr,
        next_grid_ms,
        grid_end_ms,
        event_cutoff_ms,
        out_capacity,
        out_ts_ms,
        out_last_et,
        out_last_rx,
        out_final_u,
        out_status,
        out_sec_since_gap,
        out_bid_prices,
        out_bid_qtys,
        out_ask_prices,
        out_ask_qtys,
        out_next_grid_ms,
        out_metrics);
}

int64_t book_flush_grid_until(
    void* handle,
    int64_t next_grid_ms,
    int64_t grid_end_ms,
    int64_t out_capacity,
    int64_t* out_ts_ms,
    int64_t* out_last_et,
    int64_t* out_last_rx,
    int64_t* out_final_u,
    int8_t* out_status,
    float* out_sec_since_gap,
    double* out_bid_prices,
    double* out_bid_qtys,
    double* out_ask_prices,
    double* out_ask_qtys,
    int64_t* out_next_grid_ms,
    ChunkMetricsC* out_metrics) {
    auto* eng = static_cast<BookEngine*>(handle);
    return eng->flush_grid_until(
        next_grid_ms,
        grid_end_ms,
        out_capacity,
        out_ts_ms,
        out_last_et,
        out_last_rx,
        out_final_u,
        out_status,
        out_sec_since_gap,
        out_bid_prices,
        out_bid_qtys,
        out_ask_prices,
        out_ask_qtys,
        out_next_grid_ms,
        out_metrics);
}

}  // extern "C"
