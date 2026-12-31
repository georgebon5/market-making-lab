#pragma once
#include "metrics.hpp"
#include <string>
#include <vector>

namespace mml {

/// Serialise a collection of scenario results to a JSON string.
///
/// Format:
/// {
///   "n_episodes": 200,
///   "scenarios": {
///     "Baseline (normal market)": [
///       {"name": "...", "mean_pnl": ..., "std_pnl": ..., "sharpe": ...,
///        "p10": ..., "p90": ..., "mean_drawdown": ..., "fill_rate": ...,
///        "n_hit_cap": ...}
///     ]
///   }
/// }
std::string scenarios_to_json(
    const std::vector<std::pair<std::string, std::vector<StrategyStats>>>& scenarios,
    int n_episodes);

/// Write JSON to a file. Returns true on success, false on IO error.
bool write_json_file(const std::string& path,
                     const std::vector<std::pair<std::string, std::vector<StrategyStats>>>& scenarios,
                     int n_episodes);

} // namespace mml
