#include "mml/order_flow.hpp"
#include <algorithm>
#include <cmath>

namespace mml {

// ── Shared helper ─────────────────────────────────────────────────────────────

static Time poisson_next(double rate, Time now, std::mt19937_64& rng) {
    // Inter-arrival ~ Exponential(rate); clamp to at least 1 tick.
    std::exponential_distribution<double> d(rate);
    return now + std::max(Time{1}, static_cast<Time>(std::llround(d(rng))));
}

// ── NoiseTrader ───────────────────────────────────────────────────────────────

NoiseTrader::NoiseTrader(uint64_t seed, const FlowConfig& cfg)
    : cfg_(cfg), rng_(seed) {}

Time NoiseTrader::next_arrival(Time now) {
    return poisson_next(cfg_.noise_rate, now, rng_);
}

Order NoiseTrader::make(OrderId id, Time t, Price mid) {
    std::bernoulli_distribution          side_d(0.5);
    std::uniform_int_distribution<int>   offset_d(-cfg_.noise_half_range,
                                                   cfg_.noise_half_range);
    std::uniform_int_distribution<Qty>   qty_d(1, cfg_.noise_qty_max);
    std::bernoulli_distribution          limit_d(cfg_.noise_limit_prob);

    const Side      side = side_d(rng_) ? Side::Buy : Side::Sell;
    const OrderType type = limit_d(rng_) ? OrderType::Limit : OrderType::Market;
    const Qty       qty  = qty_d(rng_);
    const Price     price = mid + offset_d(rng_);  // ignored for Market

    Order o{};
    o.id        = id;
    o.side      = side;
    o.type      = type;
    o.price     = std::max(Price{1}, price);
    o.qty       = qty;
    o.remaining = qty;
    o.time      = t;
    o.trader_id = 0;  // noise = trader_id 0
    return o;
}

// ── InformedTrader ────────────────────────────────────────────────────────────

InformedTrader::InformedTrader(uint64_t seed, const FlowConfig& cfg)
    : cfg_(cfg), rng_(seed) {}

Time InformedTrader::next_arrival(Time now) {
    return poisson_next(cfg_.informed_rate, now, rng_);
}

std::optional<Order> InformedTrader::make(OrderId id, Time t,
                                          Price best_bid, Price best_ask,
                                          Price true_value) {
    // Buy if V is sufficiently above ask; sell if V is sufficiently below bid.
    const Price edge = cfg_.informed_edge_ticks;

    Side side;
    if (best_ask > 0 && true_value > best_ask + edge) {
        side = Side::Buy;
    } else if (best_bid > 0 && true_value < best_bid - edge) {
        side = Side::Sell;
    } else {
        return std::nullopt;  // edge too small, no trade
    }

    Order o{};
    o.id        = id;
    o.side      = side;
    o.type      = OrderType::Market;
    o.price     = 0;
    o.qty       = cfg_.informed_qty;
    o.remaining = cfg_.informed_qty;
    o.time      = t;
    o.trader_id = 1;  // informed = trader_id 1
    return o;
}

// ── NewsProcess ───────────────────────────────────────────────────────────────

NewsProcess::NewsProcess(uint64_t seed, const FlowConfig& cfg)
    : cfg_(cfg), rng_(seed) {}

Time NewsProcess::next_jump(Time now) {
    return poisson_next(cfg_.news_rate, now, rng_);
}

Price NewsProcess::delta() {
    std::bernoulli_distribution sign_d(0.5);
    return sign_d(rng_) ? cfg_.news_jump_size : -cfg_.news_jump_size;
}

} // namespace mml
