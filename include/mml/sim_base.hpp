#pragma once
#include "event.hpp"
#include "order_book.hpp"
#include "order_flow.hpp"
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <queue>

namespace mml {

// ── Simulation parameters ─────────────────────────────────────────────────────

struct SimConfig {
    uint64_t seed           = 42;
    int64_t  duration       = 10'000;

    int      wakeup_every   = 10;
    int      order_latency  = 5;
    int      depth_levels   = 5;

    Price    mid0           = 10'000;
    int64_t  inventory_cap  = 200;

    double   maker_rebate   = 1e-4;
    double   taker_fee      = 3e-4;

    FlowConfig flow;
};

// ── Per-episode results ───────────────────────────────────────────────────────

struct EpisodeResult {
    double   pnl_ticks           = 0.0;
    double   cash_ticks          = 0.0;
    int64_t  final_inventory     = 0;
    int64_t  fill_count          = 0;
    Qty      qty_filled          = 0;
    double   max_drawdown        = 0.0;
    double   spread_pnl_ticks    = 0.0;
    double   adv_selection_ticks = 0.0;
    double   fee_pnl_ticks       = 0.0;
    bool     hit_cap             = false;
};

// ── SimBase ───────────────────────────────────────────────────────────────────
// Shared simulation state and event-processing logic.
// Both Simulator (batch) and MMLEnv (step-by-step gym) inherit from this.

class SimBase {
protected:
    using PQ = std::priority_queue<Event, std::vector<Event>, EventCmp>;

    static constexpr OrderId MM_ID_BASE = 1'000'000'000ULL;
    static constexpr int     VOL_WINDOW = 50;

    explicit SimBase(const SimConfig& cfg);

    void base_reset(uint64_t seed);

    void     push(EventPayload p, Time t);
    OrderId  new_flow_id()  { return flow_id_++; }
    OrderId  new_mm_id()    { return mm_id_++;   }
    uint64_t new_seq()      { return seq_++;      }

    Price  compute_mid()     const;
    void   update_mid(Price mid);
    double current_pnl()    const;

    void on_mm_fill(const Fill& fill, bool is_maker, bool is_informed = false);

    void process_noise(Time t);
    void process_informed(Time t);
    void process_news(Time t, Price delta);
    void process_strategy_order(const Order& order);

    EpisodeResult make_result() const;

    // ── State ─────────────────────────────────────────────────────────────────
    SimConfig cfg_;

    LimitOrderBook book_;
    PQ             pq_;
    Price   true_value_   = 0;
    Price   last_mid_     = 0;
    double  mm_cash_      = 0.0;
    int64_t mm_inventory_ = 0;
    bool    hit_cap_      = false;

    std::unordered_map<OrderId, Side>  mm_live_;
    std::unordered_set<OrderId>        cancelled_in_flight_;

    OrderId  flow_id_ = 1;
    OrderId  mm_id_   = MM_ID_BASE;
    uint64_t seq_     = 0;

    NoiseTrader    noise_;
    InformedTrader informed_;
    NewsProcess    news_;

    double  peak_pnl_      = 0.0;
    double  max_drawdown_  = 0.0;
    double  spread_pnl_    = 0.0;
    double  adv_selection_ = 0.0;
    double  fee_pnl_       = 0.0;
    int64_t fill_count_    = 0;
    Qty     qty_filled_    = 0;

    std::deque<Price> mid_hist_;
    double            rolling_vol_ = 0.0;

    std::vector<Fill> pending_fills_;
};

} // namespace mml
