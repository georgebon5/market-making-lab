#pragma once
#include "sim_base.hpp"
#include <array>
#include <tuple>

namespace mml {

// ── MMLEnv ────────────────────────────────────────────────────────────────────
// Step-based gym environment wrapping the C++ simulator.
// Implements the Gymnasium API: reset() / step(action) / result().
//
// Observation (10 floats, all roughly in [-1, 1]):
//   [0] time_frac     : t / duration
//   [1] inv_frac      : inventory / inventory_cap
//   [2] vol_norm      : min(rolling_vol / 10, 1)
//   [3] imbalance     : (bid_qty - ask_qty) / (bid_qty + ask_qty)
//   [4] spread_norm   : min((ask - bid) / 20, 1)
//   [5] bid_L1_norm   : min(bid_L1_qty / 100, 1)
//   [6] ask_L1_norm   : min(ask_L1_qty / 100, 1)
//   [7] pnl_norm      : tanh(current_pnl / 10000)
//   [8] mid_drift     : (mid - mid0) / mid0
//   [9] fill_sign     : (buy_fills - sell_fills) / (total_fills + 1)
//
// Action (8 discrete):
//   0 = cancel all and do not requote
//   1-7 = cancel all, requote symmetric at half_spread ∈ {2,3,5,8,12,20,30}
//
// Reward per step:
//   Δ(mark-to-market PnL) / 1000  −  0.001 * |inv_frac|

class MMLEnv : public SimBase {
public:
    static constexpr int OBS_DIM    = 10;
    static constexpr int ACTION_DIM = 8;
    static constexpr Qty QUOTE_QTY  = 10;

    using Obs = std::array<float, OBS_DIM>;

    explicit MMLEnv(SimConfig cfg);

    // Reset to a new episode.  seed_offset is added to cfg_.seed so callers
    // can iterate over independent episodes without constructing a new object.
    Obs reset(uint64_t seed_offset = 0);

    // Apply action, advance to next wakeup (or episode end).
    // Returns: (observation, reward, done, episode_result).
    // episode_result is only meaningful when done == true.
    std::tuple<Obs, float, bool, EpisodeResult> step(int action);

    int obs_dim()    const { return OBS_DIM;    }
    int action_dim() const { return ACTION_DIM; }

private:
    // Run the event loop until the next EvStrategyWakeup or episode end.
    // Returns true if a wakeup was reached, false if episode ended.
    bool run_until_wakeup();

    // Convert current pending wakeup state → observation.
    Obs make_obs() const;

    // RL bookkeeping
    double   prev_pnl_   = 0.0;
    Time     wakeup_time_ = 0;
    bool     done_        = true;
    std::vector<OrderId> live_ids_;

    // Captured at wakeup for make_obs()
    Price    obs_best_bid_   = 0;
    Price    obs_best_ask_   = 0;
    double   obs_imbalance_  = 0.0;
    double   obs_bid_L1_     = 0.0;
    double   obs_ask_L1_     = 0.0;
    double   obs_fill_sign_  = 0.0;
};

} // namespace mml
