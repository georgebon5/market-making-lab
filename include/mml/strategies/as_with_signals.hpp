#pragma once
#include "mml/strategies/avellaneda_stoikov.hpp"

namespace mml {

// Strategy 4: Avellaneda-Stoikov augmented with two signals.
//
// Order-book imbalance signal:
//   shift = imbalance() * imb_weight    (ticks)
//   reservation price += shift
//   (positive imbalance = buy pressure → lean bullish)
//
// Volatility signal:
//   vol_ratio = rolling_vol / sigma     (dimensionless)
//   spread multiplied by max(1, vol_ratio)
//   (widen quotes when realised vol exceeds baseline, capped at max_vol_factor)
struct ASSignalParams : ASParams {
    double imb_weight     = 2.0;   // ticks shift per unit of imbalance ∈ [-1,+1]
    double max_vol_factor = 3.0;   // maximum spread multiplier from vol signal
};

class ASWithSignalsStrategy : public AvellanedaStoikovStrategy {
public:
    explicit ASWithSignalsStrategy(ASSignalParams p = {})
        : AvellanedaStoikovStrategy(p), sp_(p) {}

    std::string name() const override { return "ASWithSignals"; }

    std::vector<Action> on_wakeup(const MarketState& state,
                                  std::vector<OrderId>& live) override;

private:
    ASSignalParams sp_;
};

} // namespace mml
