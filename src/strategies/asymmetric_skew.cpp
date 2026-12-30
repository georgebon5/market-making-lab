#include "mml/strategies/asymmetric_skew.hpp"
#include <algorithm>
#include <cmath>

namespace mml {

std::vector<Action> AsymmetricSkewStrategy::on_wakeup(const MarketState& state,
                                                       std::vector<OrderId>& live) {
    std::vector<Action> actions;
    for (auto id : live) actions.push_back(ActionCancel{id});
    live.clear();

    const Price mid = state.mid();
    if (mid == 0) return actions;

    const double inv_frac = std::clamp(
        static_cast<double>(state.inventory) / static_cast<double>(p_.max_inventory),
        -1.0, 1.0);

    // Widen the leg that would increase our inventory imbalance.
    const auto bid_hs = static_cast<Price>(
        std::round(p_.base_half_spread * (1.0 + p_.wide_factor * std::max(0.0, +inv_frac))));
    const auto ask_hs = static_cast<Price>(
        std::round(p_.base_half_spread * (1.0 + p_.wide_factor * std::max(0.0, -inv_frac))));

    const Price bid = std::max(Price{1}, mid - bid_hs);
    const Price ask = std::max(bid + 1,  mid + ask_hs);

    actions.push_back(ActionSubmit{Side::Buy,  bid, p_.qty});
    actions.push_back(ActionSubmit{Side::Sell, ask, p_.qty});
    return actions;
}

} // namespace mml
