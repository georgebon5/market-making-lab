#include "mml/strategies/as_with_signals.hpp"
#include <algorithm>
#include <cmath>

namespace mml {

std::vector<Action> ASWithSignalsStrategy::on_wakeup(
    const MarketState& state, std::vector<OrderId>& live) {

    std::vector<Action> actions;
    for (auto id : live) actions.push_back(ActionCancel{id});
    live.clear();

    // Base A-S quotes (reservation price + optimal spread)
    auto [base_bid, base_ask] = compute_quotes(state);
    if (base_bid == 0) return actions;

    // ── Imbalance signal ──────────────────────────────────────────────────────
    // Shift both quotes in the direction of order-book pressure.
    const double imb   = state.imbalance();                     // ∈ [-1, +1]
    const auto   shift = static_cast<Price>(
        std::round(imb * sp_.imb_weight));

    // ── Volatility signal ─────────────────────────────────────────────────────
    // Widen spread proportionally when realised vol exceeds baseline σ.
    const double sig      = (state.rolling_vol > 0.0) ? state.rolling_vol : sp_.sigma;
    const double vol_ratio = sig / sp_.sigma;
    const double vf        = std::min(sp_.max_vol_factor, std::max(1.0, vol_ratio));

    const Price base_half = (base_ask - base_bid) / 2;
    const Price new_half  = std::max(Price{1},
        static_cast<Price>(std::round(base_half * vf)));

    const Price mid_adj   = (base_bid + base_ask) / 2 + shift;
    const Price bid = std::max(Price{1}, mid_adj - new_half);
    const Price ask = std::max(bid + 1,  mid_adj + new_half);

    actions.push_back(ActionSubmit{Side::Buy,  bid, sp_.qty});
    actions.push_back(ActionSubmit{Side::Sell, ask, sp_.qty});
    return actions;
}

} // namespace mml
