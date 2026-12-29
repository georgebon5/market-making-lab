#include "mml/strategies/avellaneda_stoikov.hpp"
#include "mml/simulator.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace mml {

// ── ASParams::calibrate ───────────────────────────────────────────────────────
// Runs n_episodes with a passive null strategy to estimate σ from rolling_vol.

ASParams ASParams::calibrate(Simulator& sim, const ASParams& init,
                             int n_episodes) {
    struct Recorder : IStrategy {
        double vol_sum = 0.0;
        int    vol_n   = 0;
        std::string name() const override { return "_calibrate"; }
        std::vector<Action> on_wakeup(const MarketState& s,
                                      std::vector<OrderId>&) override {
            if (s.rolling_vol > 0.0) { vol_sum += s.rolling_vol; ++vol_n; }
            return {};
        }
    };

    Recorder rec;
    for (int i = 0; i < n_episodes; ++i) sim.run(rec);

    ASParams p = init;
    if (rec.vol_n > 0)
        p.sigma = std::max(0.1, rec.vol_sum / rec.vol_n);
    return p;
}

// ── compute_quotes ────────────────────────────────────────────────────────────
// Implements: r = mid - q·γ·σ²·(T-t),  δ = γ·σ²·(T-t)/2 + (1/γ)·ln(1+γ/κ)

AvellanedaStoikovStrategy::Quotes
AvellanedaStoikovStrategy::compute_quotes(const MarketState& state) const {
    const Price mid = state.mid();
    if (mid == 0 || episode_len_ == 0) return {0, 0};

    // σ: use rolling_vol if available, capped at 5× baseline to prevent runaway.
    const double sig_raw = (state.rolling_vol > 0.0) ? state.rolling_vol : p_.sigma;
    const double sig  = std::min(5.0 * p_.sigma, sig_raw);
    const double sig2 = sig * sig;

    // Remaining time fraction ∈ (0, 1]
    const double time_rem = std::max(0.001,
        1.0 - static_cast<double>(state.time) / episode_len_);

    // Reservation price (may be non-integer — round later)
    const double r = static_cast<double>(mid)
                   - state.inventory * p_.gamma * sig2 * time_rem;

    // Optimal half-spread (ticks)
    const double delta = p_.gamma * sig2 * time_rem / 2.0
                       + (1.0 / p_.gamma) * std::log(1.0 + p_.gamma / p_.kappa);
    const double half = std::max(1.0, delta);  // at least 1 tick

    // Clamp to ±50% of mid to prevent catastrophic quotes when σ or inventory is large.
    const double clamp = static_cast<double>(mid) * 0.5;
    const double r_clamped = std::max(mid - clamp, std::min(mid + clamp, r));

    const Price bid = std::max(Price{1},
                               static_cast<Price>(std::round(r_clamped - half)));
    const Price ask = std::max(bid + 1,
                               static_cast<Price>(std::round(r_clamped + half)));
    return {bid, ask};
}

// ── on_wakeup ─────────────────────────────────────────────────────────────────

std::vector<Action> AvellanedaStoikovStrategy::on_wakeup(
    const MarketState& state, std::vector<OrderId>& live) {

    std::vector<Action> actions;
    for (auto id : live) actions.push_back(ActionCancel{id});
    live.clear();

    auto [bid, ask] = compute_quotes(state);
    if (bid == 0) return actions;

    actions.push_back(ActionSubmit{Side::Buy,  bid, p_.qty});
    actions.push_back(ActionSubmit{Side::Sell, ask, p_.qty});
    return actions;
}

} // namespace mml
