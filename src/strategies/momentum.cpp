#include "mml/strategies/momentum.hpp"
#include <algorithm>
#include <cmath>

namespace mml {

std::vector<Action> MomentumStrategy::on_wakeup(const MarketState& state,
                                                  std::vector<OrderId>& live) {
    std::vector<Action> actions;
    for (auto id : live) actions.push_back(ActionCancel{id});
    live.clear();

    const Price mid = state.mid();
    if (mid == 0) return actions;

    // Update rolling mid history.
    mid_history_.push_back(mid);
    while (static_cast<int>(mid_history_.size()) > p_.momentum_window + 1)
        mid_history_.pop_front();

    // Momentum: fractional price change over the window, scaled to [-1, 1].
    // We scale so that a 1-tick move per wakeup == full signal.
    double momentum = 0.0;
    if (static_cast<int>(mid_history_.size()) > p_.momentum_window) {
        const Price oldest = mid_history_.front();
        if (oldest > 0) {
            const double raw = static_cast<double>(mid - oldest) / static_cast<double>(oldest);
            // 1 tick / 10000 ticks ≈ 1e-4; scale so ~5 ticks of drift → momentum ≈ 1
            momentum = std::clamp(raw * 1.0e4 / p_.momentum_window, -1.0, 1.0);
        }
    }

    // Asymmetric spread tilt from momentum signal.
    const auto bid_extra = static_cast<Price>(
        std::round(std::max(0.0, +momentum) * p_.tilt_ticks));
    const auto ask_extra = static_cast<Price>(
        std::round(std::max(0.0, -momentum) * p_.tilt_ticks));

    // Inventory skew: shift reservation price against the position.
    const auto shift = static_cast<Price>(
        std::round(state.inventory * p_.skew_per_unit));
    const Price reservation = mid - shift;

    const Price bid = std::max(Price{1}, reservation - (p_.base_half_spread + bid_extra));
    const Price ask = std::max(bid + 1,  reservation + (p_.base_half_spread + ask_extra));

    actions.push_back(ActionSubmit{Side::Buy,  bid, p_.qty});
    actions.push_back(ActionSubmit{Side::Sell, ask, p_.qty});
    return actions;
}

} // namespace mml
