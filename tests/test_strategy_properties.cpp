#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "mml/simulator.hpp"
#include "mml/strategies/fixed_spread.hpp"
#include "mml/strategies/inventory_skew.hpp"
#include "mml/strategies/adaptive_spread.hpp"
#include "mml/strategies/momentum.hpp"
#include "mml/strategies/asymmetric_skew.hpp"

using namespace mml;

// Common property: for every strategy, bid < ask and prices > 0.
// Tests cross-strategy invariants.

static SimConfig quick_cfg(uint64_t seed = 42) {
    SimConfig c;
    c.seed = seed; c.duration = 500; c.wakeup_every = 10;
    c.order_latency = 2; c.mid0 = 10'000; c.inventory_cap = 200;
    c.flow.noise_rate = 0.5; c.flow.informed_rate = 0.05;
    c.flow.news_rate = 0.001;
    return c;
}

static MarketState make_state(Price bid, Price ask, int64_t inv,
                               double vol = 1.0, int64_t t = 100,
                               int64_t ep_len = 1000) {
    MarketState s;
    s.best_bid = bid; s.best_ask = ask;
    s.inventory = inv;
    s.rolling_vol = vol;
    s.time = t; s.episode_len = ep_len;
    return s;
}

// ── Cross-strategy bid<ask invariant ─────────────────────────────────────────

TEST_CASE("All strategies: bid < ask for all inventory levels", "[strategy_props]") {
    const int64_t inventories[] = {-200, -100, -50, -10, 0, 10, 50, 100, 200};

    for (int64_t inv : inventories) {
        MarketState state = make_state(9995, 10005, inv, 1.5);
        std::vector<OrderId> live;

        // FixedSpread
        {
            FixedSpreadStrategy s({5, 10});
            auto acts = s.on_wakeup(state, live);
            live.clear();
            REQUIRE(acts.size() == 2);
            auto bid = std::get<ActionSubmit>(acts[0]).price;
            auto ask = std::get<ActionSubmit>(acts[1]).price;
            REQUIRE(bid >= 1);
            REQUIRE(ask > bid);
        }

        // InventorySkew
        {
            InventorySkewStrategy s({5, 10, 0.2});
            auto acts = s.on_wakeup(state, live);
            live.clear();
            REQUIRE(acts.size() == 2);
            auto bid = std::get<ActionSubmit>(acts[0]).price;
            auto ask = std::get<ActionSubmit>(acts[1]).price;
            REQUIRE(bid >= 1);
            REQUIRE(ask > bid);
        }

        // AdaptiveSpread
        {
            AdaptiveSpreadStrategy s;
            auto acts = s.on_wakeup(state, live);
            live.clear();
            REQUIRE(acts.size() == 2);
            auto bid = std::get<ActionSubmit>(acts[0]).price;
            auto ask = std::get<ActionSubmit>(acts[1]).price;
            REQUIRE(bid >= 1);
            REQUIRE(ask > bid);
        }

        // AsymmetricSkew
        {
            AsymmetricSkewStrategy s;
            auto acts = s.on_wakeup(state, live);
            live.clear();
            REQUIRE(acts.size() == 2);
            auto bid = std::get<ActionSubmit>(acts[0]).price;
            auto ask = std::get<ActionSubmit>(acts[1]).price;
            REQUIRE(bid >= 1);
            REQUIRE(ask > bid);
        }
    }
}

// ── Strategy cancels live orders on each wakeup ───────────────────────────────

TEST_CASE("All strategies: cancel all live orders on wakeup", "[strategy_props]") {
    MarketState state = make_state(9995, 10005, 0);

    auto verify_cancels = [&](IStrategy& s, int n_live) {
        std::vector<OrderId> live;
        for (int i = 0; i < n_live; ++i) live.push_back(OrderId{static_cast<uint64_t>(i + 1)});

        auto acts = s.on_wakeup(state, live);

        // First n_live actions should be cancels, then 2 submits
        REQUIRE(acts.size() >= static_cast<std::size_t>(n_live));
        for (int i = 0; i < n_live; ++i) {
            REQUIRE(std::holds_alternative<ActionCancel>(acts[static_cast<std::size_t>(i)]));
        }
        REQUIRE(live.empty());
    };

    FixedSpreadStrategy    s1({5, 10});
    InventorySkewStrategy  s2({5, 10, 0.2});
    AdaptiveSpreadStrategy s3;
    AsymmetricSkewStrategy s4;

    verify_cancels(s1, 3);
    verify_cancels(s2, 3);
    verify_cancels(s3, 3);
    verify_cancels(s4, 3);
}

// ── Strategies produce exactly 2 submit actions when no live orders ────────────

TEST_CASE("All strategies: exactly 2 submits with empty live list", "[strategy_props]") {
    MarketState state = make_state(9998, 10002, 0);

    auto count_submits = [&](IStrategy& s) {
        std::vector<OrderId> live;
        auto acts = s.on_wakeup(state, live);
        return std::count_if(acts.begin(), acts.end(),
            [](const Action& a) { return std::holds_alternative<ActionSubmit>(a); });
    };

    FixedSpreadStrategy    s1({5, 10});
    InventorySkewStrategy  s2({5, 10, 0.2});
    AdaptiveSpreadStrategy s3;
    AsymmetricSkewStrategy s4;

    REQUIRE(count_submits(s1) == 2);
    REQUIRE(count_submits(s2) == 2);
    REQUIRE(count_submits(s3) == 2);
    REQUIRE(count_submits(s4) == 2);
}

// ── default-constructed strategies don't crash ───────────────────────────────

TEST_CASE("All strategies: default params run full episode", "[strategy_props]") {
    auto run = [&](IStrategy& s) {
        Simulator sim(quick_cfg(99));
        auto r = sim.run(s);
        REQUIRE(r.fill_count >= 0);
    };

    FixedSpreadStrategy    s1;
    InventorySkewStrategy  s2;
    AdaptiveSpreadStrategy s3;
    AsymmetricSkewStrategy s4;
    MomentumStrategy       s5;

    run(s1); run(s2); run(s3); run(s4); run(s5);
}
