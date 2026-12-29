#pragma once
#include "types.hpp"
#include <optional>
#include <random>

namespace mml {

// ── Order-flow parameters ─────────────────────────────────────────────────────

struct FlowConfig {
    // Poisson arrival rates (events per tick)
    double noise_rate    = 0.5;
    double informed_rate = 0.05;
    double news_rate     = 0.001;

    // Noise trader
    int    noise_half_range = 10;   // price offset U(-K, K) ticks from mid
    Qty    noise_qty_max    = 20;
    double noise_limit_prob = 0.75; // probability of limit vs market order

    // Informed trader
    Price  informed_edge_ticks = 2; // trade only when |V - side_price| > this
    Qty    informed_qty        = 50;

    // News process
    Price  news_jump_size = 15;     // magnitude in ticks, sign is random
};

// ── Noise trader ──────────────────────────────────────────────────────────────
// Provides liquidity and noise: Poisson arrivals, random side and price.

class NoiseTrader {
public:
    NoiseTrader(uint64_t seed, const FlowConfig& cfg);

    // Returns absolute time of next arrival (exponential inter-arrival).
    Time next_arrival(Time now);

    // Generate one noise order. price = mid + U(-half_range, +half_range).
    // If limit and resulting price crosses the book, it matches immediately.
    Order make(OrderId id, Time t, Price mid);

private:
    FlowConfig      cfg_;
    std::mt19937_64 rng_;
};

// ── Informed trader ───────────────────────────────────────────────────────────
// Sees the hidden true value V; sends market orders when the edge is large
// enough to cover the spread and informed_edge_ticks buffer.

class InformedTrader {
public:
    InformedTrader(uint64_t seed, const FlowConfig& cfg);

    Time next_arrival(Time now);

    // Returns nullopt when the edge is insufficient (no trade).
    // best_bid / best_ask = 0 means that side is empty.
    std::optional<Order> make(OrderId id, Time t,
                              Price best_bid, Price best_ask,
                              Price true_value);

private:
    FlowConfig      cfg_;
    std::mt19937_64 rng_;
};

// ── News process ──────────────────────────────────────────────────────────────
// Poisson jumps that shift the hidden true value by ±news_jump_size.

class NewsProcess {
public:
    NewsProcess(uint64_t seed, const FlowConfig& cfg);

    Time  next_jump(Time now);
    Price delta();   // ±news_jump_size, sign drawn fresh each call

private:
    FlowConfig      cfg_;
    std::mt19937_64 rng_;
};

} // namespace mml
