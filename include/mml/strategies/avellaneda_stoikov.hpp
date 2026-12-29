#pragma once
#include "mml/strategy.hpp"

namespace mml {

class Simulator;  // forward declaration — calibrate() needs Simulator

// Parameters for the Avellaneda-Stoikov (2008) model.
struct ASParams {
    double gamma  = 0.1;   // risk-aversion coefficient
    double sigma  = 1.5;   // baseline mid-price volatility (ticks per √tick)
    double kappa  = 0.5;   // order-arrival intensity parameter
    Qty    qty    = 10;    // quote size per side

    // Estimate sigma from rolling_vol seen during calibration episodes.
    // Does NOT estimate gamma or kappa (those are hyperparameters to tune).
    static ASParams calibrate(Simulator& sim, const ASParams& init,
                              int n_episodes = 50);
};

// Strategy 3: Avellaneda-Stoikov optimal market-making.
//   reservation price : r = mid - q * γ * σ² * (T-t)
//   half-spread       : δ = γ * σ² * (T-t) / 2 + (1/γ) * ln(1 + γ/κ)
//   quotes            : bid = r - δ, ask = r + δ  (rounded to ticks)
class AvellanedaStoikovStrategy : public IStrategy {
public:
    explicit AvellanedaStoikovStrategy(ASParams p = {}) : p_(p) {}

    std::string name() const override {
        return name_override_.empty() ? "AvellanedaStoikov" : name_override_;
    }

    void on_episode_start(Price /*mid0*/, int64_t episode_len) override {
        episode_len_ = episode_len;
    }

    std::vector<Action> on_wakeup(const MarketState& state,
                                  std::vector<OrderId>& live) override;

protected:
    // Shared computation — also used by ASWithSignals.
    struct Quotes { Price bid; Price ask; };
    Quotes compute_quotes(const MarketState& state) const;

    ASParams  p_;
    int64_t   episode_len_ = 10'000;
};

} // namespace mml
