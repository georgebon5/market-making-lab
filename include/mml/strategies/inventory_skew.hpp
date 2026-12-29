#pragma once
#include "mml/strategy.hpp"

namespace mml {

// Strategy 2: fixed spread shifted by inventory.
// Reservation price = mid - inventory * skew_per_unit.
// Positive inventory (long) → shift quotes down to encourage selling.
class InventorySkewStrategy : public IStrategy {
public:
    struct Params {
        Price  half_spread    = 5;    // base half-spread (ticks)
        Qty    qty            = 10;
        double skew_per_unit  = 0.2;  // ticks to shift per unit of inventory
    };

    InventorySkewStrategy() : p_() {}
    explicit InventorySkewStrategy(Params p) : p_(p) {}

    std::string name() const override {
        return name_override_.empty() ? "InventorySkew" : name_override_;
    }

    std::vector<Action> on_wakeup(const MarketState& state,
                                  std::vector<OrderId>& live) override;

private:
    Params p_;
};

} // namespace mml
