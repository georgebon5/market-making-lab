#pragma once
#include "mml/simulator.hpp"
#include "mml/strategy.hpp"
#include <string>
#include <vector>

namespace mml {

struct EvalConfig {
    int      n_episodes = 200;
    uint64_t base_seed  = 5000;   // episode i uses seed base_seed + i
    SimConfig sim_cfg;
};

struct StrategyStats {
    std::string name;

    // PnL (tick-currency, mark-to-market)
    double mean_pnl  = 0.0;
    double std_pnl   = 0.0;
    double ci95_half = 0.0;    // 1.96 * std / sqrt(n)

    // PnL decomposition
    double mean_spread_pnl    = 0.0;   // spread revenue per episode
    double mean_adv_selection = 0.0;   // adverse selection cost per episode
    double mean_fee_pnl       = 0.0;   // net maker rebates per episode

    // Risk
    double mean_drawdown    = 0.0;
    double mean_abs_inv     = 0.0;   // mean |final inventory|

    // Distribution
    double p10              = 0.0;   // 10th-percentile PnL
    double p90              = 0.0;   // 90th-percentile PnL
    double sharpe           = 0.0;   // mean / std (episode-level)

    // Activity
    double fill_rate        = 0.0;   // fills per episode

    // Robustness
    int    n_hit_cap        = 0;     // episodes terminated by inventory cap
};

// Run strategy for n_episodes independent simulations (seed = base + i each).
// strategy.on_episode_start() is called by sim.run() at the start of each episode.
StrategyStats evaluate(IStrategy& strategy, const EvalConfig& cfg);

// Print a comparison table to stdout. title may be nullptr.
void print_table(const std::vector<StrategyStats>& rows, const char* title = nullptr);

} // namespace mml
