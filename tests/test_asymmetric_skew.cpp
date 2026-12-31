#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "mml/simulator.hpp"
#include "mml/strategies/asymmetric_skew.hpp"

using namespace mml;

static SimConfig quick_cfg(uint64_t seed = 42) {
    SimConfig c;
    c.seed = seed; c.duration = 500; c.wakeup_every = 10;
    c.order_latency = 2; c.mid0 = 10'000; c.inventory_cap = 200;
    c.flow.noise_rate = 0.5; c.flow.informed_rate = 0.05;
    c.flow.news_rate = 0.001;
    return c;
}

// ── AsymmetricSkewStrategy ────────────────────────────────────────────────────

TEST_CASE("AsymmetricSkew: neutral inventory -> symmetric spread", "[asymmetric_skew]") {
    AsymmetricSkewStrategy::Params p;
    p.base_half_spread = 20;
    p.wide_factor      = 1.0;
    p.qty              = 10;
    p.max_inventory    = 200;
    AsymmetricSkewStrategy s(p);

    MarketState state;
    state.best_bid = 9995; state.best_ask = 10005;
    state.inventory  = 0;  // neutral
    state.time = 100; state.episode_len = 1000;
    std::vector<OrderId> live;

    auto actions = s.on_wakeup(state, live);
    REQUIRE(actions.size() == 2);
    const auto& buy  = std::get<ActionSubmit>(actions[0]);
    const auto& sell = std::get<ActionSubmit>(actions[1]);

    // inv=0 → inv_frac=0 → bid_hs=ask_hs=20 → bid=9980, ask=10020
    REQUIRE(buy.price  == 9980);
    REQUIRE(sell.price == 10020);
    REQUIRE(sell.price - 10000 == 10000 - buy.price);  // symmetric around mid
}

TEST_CASE("AsymmetricSkew: long position widens bid side", "[asymmetric_skew]") {
    AsymmetricSkewStrategy::Params p;
    p.base_half_spread = 20;
    p.wide_factor      = 1.0;
    p.qty              = 10;
    p.max_inventory    = 200;
    AsymmetricSkewStrategy s(p);

    MarketState flat_state;
    flat_state.best_bid = 9995; flat_state.best_ask = 10005;
    flat_state.inventory  = 0;
    flat_state.time = 100; flat_state.episode_len = 1000;

    MarketState long_state = flat_state;
    long_state.inventory = 100;  // half of max

    std::vector<OrderId> l1, l2;
    auto flat_actions = s.on_wakeup(flat_state, l1);
    auto long_actions = s.on_wakeup(long_state, l2);

    const Price flat_bid  = std::get<ActionSubmit>(flat_actions[0]).price;
    const Price flat_ask  = std::get<ActionSubmit>(flat_actions[1]).price;
    const Price long_bid  = std::get<ActionSubmit>(long_actions[0]).price;
    const Price long_ask  = std::get<ActionSubmit>(long_actions[1]).price;

    // Long → bid_hs widens (bid moves down), ask_hs stays at base
    REQUIRE(long_bid < flat_bid);   // bid moves further below mid
    REQUIRE(long_ask == flat_ask);  // ask unchanged (ask_hs = base_hs)
}

TEST_CASE("AsymmetricSkew: short position widens ask side", "[asymmetric_skew]") {
    AsymmetricSkewStrategy::Params p;
    p.base_half_spread = 20;
    p.wide_factor      = 1.0;
    p.qty              = 10;
    p.max_inventory    = 200;
    AsymmetricSkewStrategy s(p);

    MarketState flat_state;
    flat_state.best_bid = 9995; flat_state.best_ask = 10005;
    flat_state.inventory  = 0;
    flat_state.time = 100; flat_state.episode_len = 1000;

    MarketState short_state = flat_state;
    short_state.inventory = -100;  // short, half of max

    std::vector<OrderId> l1, l2;
    auto flat_actions  = s.on_wakeup(flat_state, l1);
    auto short_actions = s.on_wakeup(short_state, l2);

    const Price flat_bid   = std::get<ActionSubmit>(flat_actions[0]).price;
    const Price flat_ask   = std::get<ActionSubmit>(flat_actions[1]).price;
    const Price short_bid  = std::get<ActionSubmit>(short_actions[0]).price;
    const Price short_ask  = std::get<ActionSubmit>(short_actions[1]).price;

    // Short → ask_hs widens (ask moves up), bid_hs stays at base
    REQUIRE(short_ask > flat_ask);  // ask moves further above mid
    REQUIRE(short_bid == flat_bid); // bid unchanged (bid_hs = base_hs)
}

TEST_CASE("AsymmetricSkew: bid < ask always", "[asymmetric_skew]") {
    AsymmetricSkewStrategy::Params p;
    p.base_half_spread = 20;
    p.wide_factor      = 1.0;
    p.qty              = 10;
    p.max_inventory    = 200;
    AsymmetricSkewStrategy s(p);

    for (int64_t inv : {-200, -100, 0, 100, 200}) {
        MarketState state;
        state.best_bid = 9995; state.best_ask = 10005;
        state.inventory  = inv;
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

TEST_CASE("AsymmetricSkew: runs full episode without crash", "[asymmetric_skew]") {
    AsymmetricSkewStrategy::Params p;
    p.base_half_spread = 20;
    p.wide_factor      = 1.0;
    p.qty              = 10;
    p.max_inventory    = 200;
    AsymmetricSkewStrategy s(p);

    Simulator sim(quick_cfg(21));
    auto r = sim.run(s);
    REQUIRE(r.fill_count >= 0);  // just no crash
}
