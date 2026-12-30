#pragma once
#include "mml/strategy.hpp"

namespace mml {

// Strategy: asymmetric spread around mid, widened on the inventory-increasing side.
//
// Unlike InventorySkew (which shifts the reservation price symmetrically),
// this strategy holds the mid fixed and independently adjusts each leg:
//   long  → wide bid, tight ask  (discourage further buying)
//   short → wide ask, tight bid  (discourage further selling)
//
// bid_hs = base_hs * (1 + wide_factor * clamp(+inv_frac, 0, 1))
// ask_hs = base_hs * (1 + wide_factor * clamp(-inv_frac, 0, 1))
//
// where inv_frac = inventory / max_inventory ∈ [-1, 1].
// At zero inventory both legs are symmetric at base_hs.
class AsymmetricSkewStrategy : public IStrategy {
public:
    struct Params {
        Price   base_half_spread = 20;    // base hs when flat (ticks)
        double  wide_factor      = 1.0;   // multiplier at max inventory
        Qty     qty              = 10;
        int64_t max_inventory    = 200;   // normalises inv_frac
    };

    AsymmetricSkewStrategy() : p_() {}
    explicit AsymmetricSkewStrategy(Params p) : p_(p) {}

    std::string name() const override {
        return name_override_.empty() ? "AsymmetricSkew" : name_override_;
    }

    std::vector<Action> on_wakeup(const MarketState& state,
                                  std::vector<OrderId>& live) override;

private:
    Params p_;
};

} // namespace mml
