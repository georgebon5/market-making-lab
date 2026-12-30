#pragma once
#include "mml/strategy.hpp"
#include <algorithm>

namespace mml {

// Strategy: inventory-skew with volatility-adaptive spread.
//
// Half-spread = clamp(base_hs + vol_factor * rolling_vol, min_hs, max_hs)
// Reservation = mid - inventory * skew_per_unit
//
// Widens automatically when market vol spikes, narrows when vol is low.
// At zero vol it falls back to exactly InventorySkewStrategy(base_hs).
class AdaptiveSpreadStrategy : public IStrategy {
public:
    struct Params {
        Price  base_half_spread = 5;    // ticks at zero vol
        double vol_factor       = 0.5;  // extra ticks per tick of rolling vol
        Price  min_half_spread  = 2;    // floor
        Price  max_half_spread  = 40;   // ceiling
        Qty    qty              = 10;
        double skew_per_unit    = 0.2;  // inventory skew (ticks per unit)
    };

    AdaptiveSpreadStrategy() : p_() {}
    explicit AdaptiveSpreadStrategy(Params p) : p_(p) {}

    std::string name() const override {
        return name_override_.empty() ? "AdaptiveSpread" : name_override_;
    }

    std::vector<Action> on_wakeup(const MarketState& state,
                                  std::vector<OrderId>& live) override;

private:
    Params p_;
};

} // namespace mml
