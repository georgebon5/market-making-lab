#pragma once
#include "mml/strategy.hpp"
#include <deque>

namespace mml {

// Strategy: momentum-aware market maker with inventory skew.
//
// Tracks mid-price changes over a rolling window of K wakeups and tilts
// the spread asymmetrically:
//   bullish (mid rising)  → widen bid, tighten ask (avoid buying into rally)
//   bearish (mid falling) → widen ask, tighten bid (avoid selling into decline)
//
// Momentum signal: m = (mid_now − mid_{t-K}) / mid_{t-K}, scaled to [-1, 1].
// bid_hs = base_hs + max(0, +m) * tilt_ticks
// ask_hs = base_hs + max(0, -m) * tilt_ticks
//
// Also applies an inventory skew term identical to InventorySkewStrategy so
// the two effects are additive and independently controlled.
class MomentumStrategy : public IStrategy {
public:
    struct Params {
        Price  base_half_spread = 15;    // base hs when flat and no momentum
        int    momentum_window  = 5;     // wakeups to look back for momentum
        double tilt_ticks       = 8.0;   // max extra hs ticks from momentum
        double skew_per_unit    = 0.2;   // inventory skew ticks per unit
        Qty    qty              = 10;
    };

    MomentumStrategy() : p_() {}
    explicit MomentumStrategy(Params p) : p_(p) {}

    std::string name() const override {
        return name_override_.empty() ? "Momentum" : name_override_;
    }

    void on_episode_start(Price mid0, int64_t /*episode_len*/) override {
        mid_history_.clear();
        if (mid0 > 0) mid_history_.push_back(mid0);
    }

    std::vector<Action> on_wakeup(const MarketState& state,
                                  std::vector<OrderId>& live) override;

private:
    Params            p_;
    std::deque<Price> mid_history_;
};

} // namespace mml
