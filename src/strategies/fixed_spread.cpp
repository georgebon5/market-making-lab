#include "mml/strategies/fixed_spread.hpp"
#include <algorithm>

namespace mml {

std::vector<Action> FixedSpreadStrategy::on_wakeup(const MarketState& state,
                                                    std::vector<OrderId>& live) {
    std::vector<Action> actions;

    for (auto id : live) actions.push_back(ActionCancel{id});
    live.clear();

    const Price mid = state.mid();
    if (mid == 0) return actions;

    const Price bid = std::max(Price{1}, mid - p_.half_spread);
    const Price ask = mid + p_.half_spread;

    actions.push_back(ActionSubmit{Side::Buy,  bid, p_.qty});
    actions.push_back(ActionSubmit{Side::Sell, ask, p_.qty});
    return actions;
}

} // namespace mml
