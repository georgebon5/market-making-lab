#pragma once
#include "sim_base.hpp"
#include "strategy.hpp"

namespace mml {

// ── Simulator ─────────────────────────────────────────────────────────────────
// Runs complete episodes to completion, dispatching on_wakeup() to a strategy.

class Simulator : public SimBase {
public:
    explicit Simulator(const SimConfig& cfg);

    EpisodeResult run(IStrategy& strategy);

private:
    void process_wakeup(Time t, IStrategy& strategy,
                        std::vector<OrderId>& live_ids);
};

} // namespace mml
