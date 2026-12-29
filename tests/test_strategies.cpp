#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "mml/simulator.hpp"
#include "mml/strategies/fixed_spread.hpp"
#include "mml/strategies/inventory_skew.hpp"
#include "mml/strategies/avellaneda_stoikov.hpp"
#include "mml/strategies/as_with_signals.hpp"

using namespace mml;

static SimConfig quick_cfg(uint64_t seed = 42) {
    SimConfig c;
    c.seed = seed; c.duration = 500; c.wakeup_every = 10;
    c.order_latency = 2; c.mid0 = 10'000; c.inventory_cap = 200;
    c.flow.noise_rate = 0.5; c.flow.informed_rate = 0.05;
    c.flow.news_rate = 0.001;
    return c;
}

// ── FixedSpread ───────────────────────────────────────────────────────────────

TEST_CASE("FixedSpread: gets fills over a full episode", "[strategies]") {
    FixedSpreadStrategy s({5, 10});
    Simulator sim(quick_cfg(1));
    auto r = sim.run(s);
    REQUIRE(r.fill_count > 0);
}

TEST_CASE("FixedSpread: quotes are symmetric around mid", "[strategies]") {
    // Verify via a wakeup on a fresh state
    FixedSpreadStrategy s({5, 10});

    MarketState state;
    state.best_bid = 9995; state.best_ask = 10005;
    state.time = 100; state.episode_len = 1000;
    std::vector<OrderId> live;
    auto actions = s.on_wakeup(state, live);

    // 2 submits (after 0 cancels since live is empty)
    REQUIRE(actions.size() == 2);
    const auto& buy  = std::get<ActionSubmit>(actions[0]);
    const auto& sell = std::get<ActionSubmit>(actions[1]);
    REQUIRE(buy.side  == Side::Buy);
    REQUIRE(sell.side == Side::Sell);
    REQUIRE(buy.price  == 9995);   // mid=10000, half=5
    REQUIRE(sell.price == 10005);
}

// ── InventorySkew ─────────────────────────────────────────────────────────────

TEST_CASE("InventorySkew: long position shifts quotes down", "[strategies]") {
    InventorySkewStrategy s({5, 10, 1.0});  // 1 tick per unit inventory

    MarketState state;
    state.best_bid = 9995; state.best_ask = 10005;
    state.inventory = 10;   // long 10 units
    state.time = 100; state.episode_len = 1000;
    std::vector<OrderId> live;

    auto actions = s.on_wakeup(state, live);
    const auto& buy  = std::get<ActionSubmit>(actions[0]);
    const auto& sell = std::get<ActionSubmit>(actions[1]);

    // Reservation = 10000 - 10 = 9990; bid = 9985, ask = 9995
    REQUIRE(buy.price  == 9985);
    REQUIRE(sell.price == 9995);
}

TEST_CASE("InventorySkew: short position shifts quotes up", "[strategies]") {
    InventorySkewStrategy s({5, 10, 1.0});

    MarketState state;
    state.best_bid = 9995; state.best_ask = 10005;
    state.inventory = -10;  // short 10 units
    state.time = 100; state.episode_len = 1000;
    std::vector<OrderId> live;

    auto actions = s.on_wakeup(state, live);
    const auto& buy  = std::get<ActionSubmit>(actions[0]);
    const auto& sell = std::get<ActionSubmit>(actions[1]);

    // Reservation = 10000 + 10 = 10010; bid = 10005, ask = 10015
    REQUIRE(buy.price  == 10005);
    REQUIRE(sell.price == 10015);
}

// ── AvellanedaStoikov ─────────────────────────────────────────────────────────

TEST_CASE("AvellanedaStoikov: bid < ask always", "[strategies]") {
    ASParams p; p.gamma = 0.1; p.sigma = 1.5; p.kappa = 0.5; p.qty = 10;
    AvellanedaStoikovStrategy s(p);

    for (int64_t inv : {-50, -10, 0, 10, 50}) {
        MarketState state;
        state.best_bid = 9995; state.best_ask = 10005;
        state.inventory = inv;
        state.rolling_vol = 1.5;
        state.time = 500; state.episode_len = 1000;
        std::vector<OrderId> live;
        auto actions = s.on_wakeup(state, live);

        REQUIRE(actions.size() == 2);
        const auto& buy  = std::get<ActionSubmit>(actions[0]);
        const auto& sell = std::get<ActionSubmit>(actions[1]);
        REQUIRE(buy.price  >= 1);
        REQUIRE(sell.price > buy.price);
    }
}

TEST_CASE("AvellanedaStoikov: long inventory pulls quotes below mid", "[strategies]") {
    ASParams p; p.gamma = 0.5; p.sigma = 2.0; p.kappa = 0.5; p.qty = 10;
    AvellanedaStoikovStrategy s(p);

    MarketState state;
    state.best_bid = 9998; state.best_ask = 10002;
    state.inventory = 50;   // large long position
    state.rolling_vol = 2.0;
    state.time = 100; state.episode_len = 1000;
    std::vector<OrderId> live;

    auto actions = s.on_wakeup(state, live);
    const auto& sell = std::get<ActionSubmit>(actions[1]);

    // With large long, reservation < mid → ask pulled below mid+half_spread
    REQUIRE(sell.price < 10002 + 10);  // ask is below the neutral ask
}

TEST_CASE("AvellanedaStoikov: calibrate returns finite sigma", "[strategies]") {
    SimConfig cfg = quick_cfg(99);
    Simulator sim(cfg);
    ASParams init; init.gamma = 0.1; init.kappa = 0.5; init.qty = 10;
    auto calibrated = ASParams::calibrate(sim, init, 20);

    REQUIRE(calibrated.sigma > 0.0);
    REQUIRE(calibrated.sigma < 1000.0);
}

// ── ASWithSignals ─────────────────────────────────────────────────────────────

TEST_CASE("ASWithSignals: positive imbalance shifts ask up", "[strategies]") {
    ASSignalParams p;
    p.gamma = 0.1; p.sigma = 1.5; p.kappa = 0.5; p.qty = 10;
    p.imb_weight = 5.0; p.max_vol_factor = 3.0;
    ASWithSignalsStrategy sig(p);
    sig.on_episode_start(10000, 1000);

    // Build base quotes without signal
    ASParams base_p; base_p.gamma=p.gamma; base_p.sigma=p.sigma;
    base_p.kappa=p.kappa; base_p.qty=p.qty;
    AvellanedaStoikovStrategy base(base_p);
    base.on_episode_start(10000, 1000);

    MarketState state;
    state.best_bid = 9995; state.best_ask = 10005;
    state.inventory = 0;
    state.rolling_vol = 1.5;
    state.time = 100; state.episode_len = 1000;

    // Positive imbalance: all bids, no asks
    state.depth.bids = {{9995, 100}};
    state.depth.asks = {};   // imbalance = +1

    std::vector<OrderId> live_sig, live_base;
    auto sig_actions  = sig.on_wakeup(state, live_sig);
    auto base_actions = base.on_wakeup(state, live_base);

    const Price sig_ask  = std::get<ActionSubmit>(sig_actions[1]).price;
    const Price base_ask = std::get<ActionSubmit>(base_actions[1]).price;

    // With positive imbalance, signal shifts quotes up
    REQUIRE(sig_ask >= base_ask);
}

TEST_CASE("ASWithSignals: high vol widens spread", "[strategies]") {
    ASSignalParams p;
    p.gamma = 0.1; p.sigma = 1.0; p.kappa = 0.5; p.qty = 10;
    p.imb_weight = 0.0; p.max_vol_factor = 3.0;  // disable imbalance
    ASWithSignalsStrategy s(p);
    s.on_episode_start(10000, 1000);

    MarketState base_state;
    base_state.best_bid = 9995; base_state.best_ask = 10005;
    base_state.inventory = 0; base_state.time = 100; base_state.episode_len = 1000;

    MarketState high_vol_state = base_state;
    base_state.rolling_vol    = 1.0;  // = sigma
    high_vol_state.rolling_vol = 3.0;  // 3× sigma

    std::vector<OrderId> l1, l2;
    auto base_actions = s.on_wakeup(base_state, l1);
    auto hv_actions   = s.on_wakeup(high_vol_state, l2);

    const Price base_spread = std::get<ActionSubmit>(base_actions[1]).price
                            - std::get<ActionSubmit>(base_actions[0]).price;
    const Price hv_spread   = std::get<ActionSubmit>(hv_actions[1]).price
                            - std::get<ActionSubmit>(hv_actions[0]).price;

    REQUIRE(hv_spread >= base_spread);
}
