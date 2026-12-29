#include "mml/strategies/inventory_skew.hpp"
#include <algorithm>
#include <cmath>

namespace mml {

std::vector<Action> InventorySkewStrategy::on_wakeup(const MarketState& state,
                                                      std::vector<OrderId>& live) {
    std::vector<Action> actions;

    for (auto id : live) actions.push_back(ActionCancel{id});
    live.clear();

    const Price mid = state.mid();
    if (mid == 0) return actions;

    // Reservation price: shifts against the current inventory position.
    const auto shift = static_cast<Price>(
        std::round(state.inventory * p_.skew_per_unit));
    const Price reservation = mid - shift;

    const Price bid = std::max(Price{1}, reservation - p_.half_spread);
    const Price ask = std::max(bid + 1,  reservation + p_.half_spread);

    actions.push_back(ActionSubmit{Side::Buy,  bid, p_.qty});
    actions.push_back(ActionSubmit{Side::Sell, ask, p_.qty});
    return actions;
}

} // namespace mml
