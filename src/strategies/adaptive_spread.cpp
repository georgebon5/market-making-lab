#include "mml/strategies/adaptive_spread.hpp"
#include <algorithm>
#include <cmath>

namespace mml {

std::vector<Action> AdaptiveSpreadStrategy::on_wakeup(const MarketState& state,
                                                       std::vector<OrderId>& live) {
    std::vector<Action> actions;

    for (auto id : live) actions.push_back(ActionCancel{id});
    live.clear();

    const Price mid = state.mid();
    if (mid == 0) return actions;

    // Volatility-adjusted half-spread
    const double raw_hs = static_cast<double>(p_.base_half_spread)
                        + p_.vol_factor * state.rolling_vol;
    const Price half_spread = static_cast<Price>(
        std::clamp(std::round(raw_hs),
                   static_cast<double>(p_.min_half_spread),
                   static_cast<double>(p_.max_half_spread)));

    // Inventory skew (reservation price)
    const auto shift = static_cast<Price>(
        std::round(state.inventory * p_.skew_per_unit));
    const Price reservation = mid - shift;

    const Price bid = std::max(Price{1}, reservation - half_spread);
    const Price ask = std::max(bid + 1,  reservation + half_spread);

    actions.push_back(ActionSubmit{Side::Buy,  bid, p_.qty});
    actions.push_back(ActionSubmit{Side::Sell, ask, p_.qty});
    return actions;
}

} // namespace mml
