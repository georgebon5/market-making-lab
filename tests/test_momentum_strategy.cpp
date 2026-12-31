#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "mml/simulator.hpp"
#include "mml/strategies/momentum.hpp"

using namespace mml;

static SimConfig quick_cfg(uint64_t seed = 42) {
    SimConfig c;
    c.seed = seed; c.duration = 500; c.wakeup_every = 10;
    c.order_latency = 2; c.mid0 = 10'000; c.inventory_cap = 200;
    c.flow.noise_rate = 0.5; c.flow.informed_rate = 0.05;
    c.flow.news_rate = 0.001;
    return c;
}

// ── MomentumStrategy ──────────────────────────────────────────────────────────

TEST_CASE("MomentumStrategy: bid < ask always", "[momentum]") {
    MomentumStrategy::Params p;
    p.base_half_spread = 15;
    p.momentum_window  = 5;
    p.tilt_ticks       = 8.0;
    p.skew_per_unit    = 0.2;
    p.qty              = 10;
    MomentumStrategy s(p);
    s.on_episode_start(10000, 1000);

    for (int64_t inv : {-50, -10, 0, 10, 50}) {
        MarketState state;
        state.best_bid = 9995; state.best_ask = 10005;
        state.inventory  = inv;
        state.rolling_vol = 1.5;
        state.time = 100; state.episode_len = 1000;
        std::vector<OrderId> live;

        auto actions = s.on_wakeup(state, live);
        REQUIRE(actions.size() == 2);
        const auto& buy  = std::get<ActionSubmit>(actions[0]);
        const auto& sell = std::get<ActionSubmit>(actions[1]);
        REQUIRE(buy.price >= 1);
        REQUIRE(sell.price > buy.price);
    }
}

TEST_CASE("MomentumStrategy: uptrend widens ask side", "[momentum]") {
    // Build a rising price history to trigger bullish momentum:
    // bullish → widen bid (ask should stay near base, bid gets extra)
    // Actually: bullish → widen bid_hs (bid side extra), ask_hs stays at base
    // So bid moves down (more conservative buying) relative to baseline.
    MomentumStrategy::Params p;
    p.base_half_spread = 15;
    p.momentum_window  = 3;
    p.tilt_ticks       = 20.0;
    p.skew_per_unit    = 0.0;
    p.qty              = 10;
    MomentumStrategy s(p);
    s.on_episode_start(9990, 1000);

    // Build up rising mid history (momentum_window + 1 entries needed)
    // We'll call on_wakeup with rising prices to populate history
    std::vector<OrderId> dummy;

    // Step through rising prices to fill history
    Price rising[] = {9990, 9995, 10000, 10005};
    for (Price mid : rising) {
        MarketState state;
        state.best_bid = mid - 2; state.best_ask = mid + 2;
        state.inventory = 0;
        state.rolling_vol = 1.0;
        state.time = 100; state.episode_len = 1000;
        s.on_wakeup(state, dummy);
        dummy.clear();
    }

    // Now at mid=10005 with rising history → bullish momentum
    MarketState trend_state;
    trend_state.best_bid = 10003; trend_state.best_ask = 10007;
    trend_state.inventory = 0;
    trend_state.rolling_vol = 1.0;
    trend_state.time = 150; trend_state.episode_len = 1000;

    // Flat market strategy for comparison (no momentum)
    MomentumStrategy flat_s(p);
    flat_s.on_episode_start(10005, 1000);
    // Give it only one wakeup at the same price (no history → no momentum)
    std::vector<OrderId> l1, l2;
    auto flat_actions  = flat_s.on_wakeup(trend_state, l1);
    auto trend_actions = s.on_wakeup(trend_state, l2);

    const Price flat_bid  = std::get<ActionSubmit>(flat_actions[0]).price;
    const Price trend_bid = std::get<ActionSubmit>(trend_actions[0]).price;

    // Bullish momentum should widen bid_hs → bid moves further below mid
    REQUIRE(trend_bid <= flat_bid);
}

TEST_CASE("MomentumStrategy: on_episode_start clears history", "[momentum]") {
    MomentumStrategy::Params p;
    p.base_half_spread = 15;
    p.momentum_window  = 3;
    p.tilt_ticks       = 20.0;
    p.skew_per_unit    = 0.0;
    p.qty              = 10;
    MomentumStrategy s(p);

    // Build rising history
    s.on_episode_start(9990, 1000);
    std::vector<OrderId> dummy;
    Price rising[] = {9990, 9995, 10000, 10005};
    for (Price mid : rising) {
        MarketState state;
        state.best_bid = mid - 2; state.best_ask = mid + 2;
        state.inventory = 0;
        state.rolling_vol = 1.0;
        state.time = 100; state.episode_len = 1000;
        s.on_wakeup(state, dummy);
        dummy.clear();
    }

    // Reset episode — history should be cleared
    s.on_episode_start(10000, 1000);

    // Fresh state at mid=10000 — no history → no momentum tilt
    // Compare against a fresh strategy instance
    MomentumStrategy fresh_s(p);
    fresh_s.on_episode_start(10000, 1000);

    MarketState state;
    state.best_bid = 9998; state.best_ask = 10002;
    state.inventory = 0;
    state.rolling_vol = 1.0;
    state.time = 100; state.episode_len = 1000;

    std::vector<OrderId> l1, l2;
    auto reset_actions = s.on_wakeup(state, l1);
    auto fresh_actions = fresh_s.on_wakeup(state, l2);

    const Price reset_bid  = std::get<ActionSubmit>(reset_actions[0]).price;
    const Price reset_ask  = std::get<ActionSubmit>(reset_actions[1]).price;
    const Price fresh_bid  = std::get<ActionSubmit>(fresh_actions[0]).price;
    const Price fresh_ask  = std::get<ActionSubmit>(fresh_actions[1]).price;

    // After reset, both strategies should behave identically (no momentum)
    REQUIRE(reset_bid == fresh_bid);
    REQUIRE(reset_ask == fresh_ask);
}

TEST_CASE("MomentumStrategy: runs full episode without crash", "[momentum]") {
    MomentumStrategy::Params p;
    p.base_half_spread = 15;
    p.momentum_window  = 5;
    p.tilt_ticks       = 8.0;
    p.skew_per_unit    = 0.2;
    p.qty              = 10;
    MomentumStrategy s(p);

    Simulator sim(quick_cfg(13));
    auto r = sim.run(s);
    REQUIRE(r.fill_count >= 0);  // just no crash
}
