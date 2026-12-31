#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "mml/simulator.hpp"
#include "mml/strategies/adaptive_spread.hpp"

using namespace mml;

static SimConfig quick_cfg(uint64_t seed = 42) {
    SimConfig c;
    c.seed = seed; c.duration = 500; c.wakeup_every = 10;
    c.order_latency = 2; c.mid0 = 10'000; c.inventory_cap = 200;
    c.flow.noise_rate = 0.5; c.flow.informed_rate = 0.05;
    c.flow.news_rate = 0.001;
    return c;
}

// ── AdaptiveSpread ────────────────────────────────────────────────────────────

TEST_CASE("AdaptiveSpread: zero vol -> base half-spread", "[adaptive_spread]") {
    // base_half_spread=5, vol_factor=0.5 → at rolling_vol=0 → half_spread=5
    AdaptiveSpreadStrategy::Params p;
    p.base_half_spread = 5;
    p.vol_factor       = 0.5;
    p.min_half_spread  = 2;
    p.max_half_spread  = 40;
    p.qty              = 10;
    p.skew_per_unit    = 0.0;  // no skew for this test
    AdaptiveSpreadStrategy s(p);

    MarketState state;
    state.best_bid = 9995; state.best_ask = 10005;
    state.inventory  = 0;
    state.rolling_vol = 0.0;
    state.time = 100; state.episode_len = 1000;
    std::vector<OrderId> live;

    auto actions = s.on_wakeup(state, live);
    REQUIRE(actions.size() == 2);
    const auto& buy  = std::get<ActionSubmit>(actions[0]);
    const auto& sell = std::get<ActionSubmit>(actions[1]);

    // mid=10000, half_spread=5 → bid=9995, ask=10005
    REQUIRE(buy.price  == 9995);
    REQUIRE(sell.price == 10005);
}

TEST_CASE("AdaptiveSpread: high vol widens spread", "[adaptive_spread]") {
    AdaptiveSpreadStrategy::Params p;
    p.base_half_spread = 5;
    p.vol_factor       = 0.5;
    p.min_half_spread  = 2;
    p.max_half_spread  = 40;
    p.qty              = 10;
    p.skew_per_unit    = 0.0;
    AdaptiveSpreadStrategy s(p);

    MarketState base_state;
    base_state.best_bid = 9995; base_state.best_ask = 10005;
    base_state.inventory = 0;
    base_state.time = 100; base_state.episode_len = 1000;

    MarketState high_vol_state = base_state;
    base_state.rolling_vol    = 0.0;
    high_vol_state.rolling_vol = 10.0;

    std::vector<OrderId> l1, l2;
    auto base_actions = s.on_wakeup(base_state, l1);
    auto hv_actions   = s.on_wakeup(high_vol_state, l2);

    const Price base_spread = std::get<ActionSubmit>(base_actions[1]).price
                            - std::get<ActionSubmit>(base_actions[0]).price;
    const Price hv_spread   = std::get<ActionSubmit>(hv_actions[1]).price
                            - std::get<ActionSubmit>(hv_actions[0]).price;

    REQUIRE(hv_spread > base_spread);
}

TEST_CASE("AdaptiveSpread: spread clamped to [min_hs, max_hs]", "[adaptive_spread]") {
    AdaptiveSpreadStrategy::Params p;
    p.base_half_spread = 5;
    p.vol_factor       = 0.5;
    p.min_half_spread  = 2;
    p.max_half_spread  = 40;
    p.qty              = 10;
    p.skew_per_unit    = 0.0;
    AdaptiveSpreadStrategy s(p);

    MarketState state;
    state.best_bid = 9995; state.best_ask = 10005;
    state.inventory  = 0;
    state.rolling_vol = 1000.0;  // enormous → should clamp to max_hs=40
    state.time = 100; state.episode_len = 1000;
    std::vector<OrderId> live;

    auto actions = s.on_wakeup(state, live);
    REQUIRE(actions.size() == 2);
    const auto& buy  = std::get<ActionSubmit>(actions[0]);
    const auto& sell = std::get<ActionSubmit>(actions[1]);

    // half_spread clamped to 40 → spread = 80
    REQUIRE((sell.price - buy.price) == 80);
}

TEST_CASE("AdaptiveSpread: bid < ask always", "[adaptive_spread]") {
    AdaptiveSpreadStrategy::Params p;
    p.base_half_spread = 5;
    p.vol_factor       = 0.5;
    p.min_half_spread  = 2;
    p.max_half_spread  = 40;
    p.qty              = 10;
    p.skew_per_unit    = 0.2;
    AdaptiveSpreadStrategy s(p);

    for (int64_t inv : {-100, -50, 0, 50, 100}) {
        MarketState state;
        state.best_bid = 9995; state.best_ask = 10005;
        state.inventory  = inv;
        state.rolling_vol = 2.0;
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

TEST_CASE("AdaptiveSpread: inventory skew shifts reservation", "[adaptive_spread]") {
    // Positive inventory → reservation < mid → quotes shift down
    AdaptiveSpreadStrategy::Params p;
    p.base_half_spread = 5;
    p.vol_factor       = 0.0;  // disable vol-spread for clarity
    p.min_half_spread  = 2;
    p.max_half_spread  = 40;
    p.qty              = 10;
    p.skew_per_unit    = 1.0;  // 1 tick per unit
    AdaptiveSpreadStrategy s(p);

    MarketState flat_state;
    flat_state.best_bid = 9995; flat_state.best_ask = 10005;
    flat_state.inventory  = 0;
    flat_state.rolling_vol = 0.0;
    flat_state.time = 100; flat_state.episode_len = 1000;

    MarketState long_state = flat_state;
    long_state.inventory = 10;  // long 10 units

    std::vector<OrderId> l1, l2;
    auto flat_actions = s.on_wakeup(flat_state, l1);
    auto long_actions = s.on_wakeup(long_state, l2);

    const Price flat_bid = std::get<ActionSubmit>(flat_actions[0]).price;
    const Price long_bid = std::get<ActionSubmit>(long_actions[0]).price;

    // Long position should shift bid down (reservation = 10000 - 10 = 9990)
    REQUIRE(long_bid < flat_bid);
}

TEST_CASE("AdaptiveSpread: runs full episode without crash", "[adaptive_spread]") {
    AdaptiveSpreadStrategy::Params p;
    p.base_half_spread = 5;
    p.vol_factor       = 0.5;
    p.min_half_spread  = 2;
    p.max_half_spread  = 40;
    p.qty              = 10;
    p.skew_per_unit    = 0.2;
    AdaptiveSpreadStrategy s(p);

    Simulator sim(quick_cfg(7));
    auto r = sim.run(s);
    REQUIRE(r.fill_count >= 0);  // just no crash
}
