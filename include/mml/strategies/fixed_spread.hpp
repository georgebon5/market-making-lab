#pragma once
#include "mml/strategy.hpp"

namespace mml {

// Strategy 1: symmetric fixed spread around mid.
// Cancels and re-quotes every wakeup. No inventory management.
class FixedSpreadStrategy : public IStrategy {
public:
    struct Params {
        Price half_spread = 5;   // ticks each side from mid
        Qty   qty         = 10;
    };

    FixedSpreadStrategy() : p_() {}
    explicit FixedSpreadStrategy(Params p) : p_(p) {}

    std::string name() const override { return "FixedSpread"; }

    std::vector<Action> on_wakeup(const MarketState& state,
                                  std::vector<OrderId>& live) override;

private:
    Params p_;
};

} // namespace mml
