#pragma once
#include "types.hpp"
#include <string>
#include <variant>
#include <vector>

namespace mml {

// ── Snapshot of the order book visible to strategies ─────────────────────────

struct BookSnapshot {
    std::vector<std::pair<Price, Qty>> bids;  // shallow → deep
    std::vector<std::pair<Price, Qty>> asks;
};

// ── All information a strategy sees at each wakeup ───────────────────────────
// Strategies must NOT receive true_value or future data — this struct is the
// only channel between the simulator and any strategy.

struct MarketState {
    Price        best_bid    = 0;
    Price        best_ask    = 0;
    int64_t      inventory   = 0;    // MM net position in units
    double       cash_ticks  = 0.0;  // cumulative cash PnL (tick-currency)
    BookSnapshot depth;
    std::vector<Fill> recent_fills;  // fills since last wakeup involving MM
    double       rolling_vol = 0.0;  // mid-price σ, ticks, rolling window
    Time         time        = 0;
    int64_t      episode_len = 0;

    // Derived helpers (computed from visible data only)
    Price mid() const noexcept {
        if (best_bid > 0 && best_ask > 0) return (best_bid + best_ask) / 2;
        return best_bid > 0 ? best_bid : best_ask;
    }

    // Order-book imbalance ∈ [-1, +1]: positive → more bid pressure
    double imbalance() const noexcept {
        Qty bq = 0, aq = 0;
        for (auto& [p, q] : depth.bids) bq += q;
        for (auto& [p, q] : depth.asks) aq += q;
        const Qty total = bq + aq;
        return total == 0 ? 0.0 : static_cast<double>(bq - aq) / total;
    }
};

// ── Actions a strategy can submit ────────────────────────────────────────────

struct ActionSubmit {
    Side  side;
    Price price;
    Qty   qty;
};

struct ActionCancel {
    OrderId id;  // must be an ID previously returned from the simulator
};

using Action = std::variant<ActionSubmit, ActionCancel>;

// ── Strategy interface ────────────────────────────────────────────────────────

class IStrategy {
public:
    virtual ~IStrategy() = default;

    virtual std::string name() const = 0;

    // Override the display name for this instance (e.g. ablation / tuning variants).
    void set_name(std::string n) { name_override_ = std::move(n); }

    // Called once before each episode (safe to reset internal state here).
    virtual void on_episode_start(Price /*mid0*/, int64_t /*episode_len*/) {}

    // Called every wakeup_interval ticks. Return actions to submit/cancel.
    // Returned OrderIds from prior ActionSubmit calls are tracked by the
    // simulator; use them in ActionCancel to remove stale quotes.
    virtual std::vector<Action> on_wakeup(const MarketState& state,
                                          std::vector<OrderId>& live_ids) = 0;

protected:
    std::string name_override_;
};

} // namespace mml
