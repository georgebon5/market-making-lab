#pragma once
#include "event.hpp"
#include "order_book.hpp"
#include "order_flow.hpp"
#include "strategy.hpp"
#include <deque>
#include <memory>
#include <queue>
#include <unordered_map>
#include <unordered_set>

namespace mml {

// ── Simulation parameters ─────────────────────────────────────────────────────

struct SimConfig {
    uint64_t seed           = 42;
    int64_t  duration       = 10'000;   // ticks per episode

    int      wakeup_every   = 10;       // ticks between strategy decisions
    int      order_latency  = 5;        // ticks delay on MM order arrival
    int      depth_levels   = 5;        // book snapshot depth passed to strategy

    Price    mid0           = 10'000;   // initial true value and reference mid
    int64_t  inventory_cap  = 200;      // |inventory| > cap → episode ends early

    double   maker_rebate   = 1e-4;     // fraction of fill notional (price × qty)
    double   taker_fee      = 3e-4;     // MM never takes (all limit), included for future

    FlowConfig flow;
};

// ── Per-episode results ───────────────────────────────────────────────────────

struct EpisodeResult {
    double   pnl_ticks;           // mark-to-market at end: cash + inventory × mid
    double   cash_ticks;          // cash component (excludes inventory position)
    int64_t  final_inventory;
    int64_t  fill_count;          // MM fills (passive)
    Qty      qty_filled;
    double   max_drawdown;        // peak-to-trough of running pnl_ticks
    double   spread_pnl_ticks;    // sum of (fill_price − mid)*sign per fill
    double   adv_selection_ticks; // losses to informed traders: Σ |V − fill_price| × qty
    double   fee_pnl_ticks;       // net maker rebates earned (always ≥ 0 for passive MM)
    bool     hit_cap;             // episode terminated by inventory cap
};

// ── Simulator ─────────────────────────────────────────────────────────────────

class Simulator {
public:
    explicit Simulator(const SimConfig& cfg);

    // Run one episode. Returns metrics. Can be called repeatedly for different
    // strategy instances or seeds (reset() is called internally).
    EpisodeResult run(IStrategy& strategy);

private:
    using PQ = std::priority_queue<Event, std::vector<Event>, EventCmp>;

    SimConfig cfg_;

    // ── Per-episode mutable state (reset in run()) ────────────────────────────
    LimitOrderBook book_;
    PQ             pq_;
    Price   true_value_;
    Price   last_mid_;
    double  mm_cash_;
    int64_t mm_inventory_;
    bool    hit_cap_;

    // MM order tracking: id → Side of MM's quote
    std::unordered_map<OrderId, Side>  mm_live_;
    std::unordered_set<OrderId>        cancelled_in_flight_; // cancelled before latency expired

    // Order-ID counters (flow uses [1, MM_ID_BASE), MM uses [MM_ID_BASE, ...))
    static constexpr OrderId MM_ID_BASE = 1'000'000'000ULL;
    OrderId  flow_id_;   // next flow order ID
    OrderId  mm_id_;     // next MM order ID
    uint64_t seq_;       // monotone event sequence number

    // Order-flow generators (each owns its own seeded RNG)
    NoiseTrader    noise_;
    InformedTrader informed_;
    NewsProcess    news_;

    // PnL tracking
    double   peak_pnl_;
    double   max_drawdown_;
    double   spread_pnl_;
    double   adv_selection_;   // accumulated adverse selection cost
    double   fee_pnl_;         // accumulated maker rebates
    int64_t  fill_count_;
    Qty      qty_filled_;

    // Volatility: rolling std-dev of mid-price changes
    std::deque<Price> mid_hist_;
    double            rolling_vol_;
    static constexpr int VOL_WINDOW = 50;

    // Fills collected since last strategy wakeup
    std::vector<Fill> pending_fills_;

    // ── Helpers ───────────────────────────────────────────────────────────────
    OrderId  new_flow_id()  { return flow_id_++; }
    OrderId  new_mm_id()    { return mm_id_++;   }
    uint64_t new_seq()      { return seq_++;      }

    void push(EventPayload p, Time t);
    Price compute_mid() const;
    void  update_mid(Price mid);
    double current_pnl() const;

    void on_mm_fill(const Fill& fill, bool is_maker, bool is_informed = false);

    void process_noise(Time t);
    void process_informed(Time t);
    void process_news(Time t, Price delta);
    void process_strategy_order(const Order& order);
    void process_wakeup(Time t, IStrategy& strategy,
                        std::vector<OrderId>& live_ids);

    EpisodeResult make_result() const;
};

} // namespace mml
