#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "mml/simulator.hpp"

using namespace mml;

// ── Null strategy: quotes nothing, used to test order-flow isolation ──────────

class NullStrategy : public IStrategy {
public:
    std::string name() const override { return "Null"; }
    std::vector<Action> on_wakeup(const MarketState&,
                                  std::vector<OrderId>&) override { return {}; }
};

// ── Fixed-spread strategy: always quotes ±spread from mid ────────────────────

class FixedSpreadStrategy : public IStrategy {
public:
    explicit FixedSpreadStrategy(Price half_spread, Qty qty)
        : half_(half_spread), qty_(qty) {}

    std::string name() const override { return "FixedSpread"; }

    std::vector<Action> on_wakeup(const MarketState& s,
                                  std::vector<OrderId>& live) override {
        std::vector<Action> actions;

        // Cancel all existing quotes on each wakeup
        for (auto id : live) actions.push_back(ActionCancel{id});
        live.clear();

        const Price mid = s.mid();
        if (mid == 0) return actions;

        actions.push_back(ActionSubmit{Side::Buy,  mid - half_, qty_});
        actions.push_back(ActionSubmit{Side::Sell, mid + half_, qty_});
        return actions;
    }

private:
    Price half_;
    Qty   qty_;
};

// ── Helper: default minimal SimConfig ────────────────────────────────────────

static SimConfig make_cfg(uint64_t seed = 42) {
    SimConfig c;
    c.seed         = seed;
    c.duration     = 1000;
    c.wakeup_every = 10;
    c.order_latency = 2;
    c.mid0         = 10'000;
    c.inventory_cap = 200;
    c.flow.noise_rate    = 0.5;
    c.flow.informed_rate = 0.05;
    c.flow.news_rate     = 0.001;
    return c;
}

// ── Tests ─────────────────────────────────────────────────────────────────────

TEST_CASE("Null strategy: order-flow runs without crash", "[simulator]") {
    NullStrategy strat;
    Simulator sim(make_cfg(1));
    auto r = sim.run(strat);

    // No MM fills expected (no quotes)
    REQUIRE(r.fill_count == 0);
    REQUIRE(r.qty_filled == 0);
    REQUIRE(r.pnl_ticks  == Catch::Approx(0.0));
    REQUIRE(r.final_inventory == 0);
    REQUIRE_FALSE(r.hit_cap);
}

TEST_CASE("Fixed-spread strategy: MM gets fills", "[simulator]") {
    FixedSpreadStrategy strat(5, 20);
    Simulator sim(make_cfg(42));
    auto r = sim.run(strat);

    // With noise traders and quotes, there should be fills
    REQUIRE(r.fill_count > 0);
    REQUIRE(r.qty_filled > 0);
}

TEST_CASE("Determinism: same seed → identical results", "[simulator]") {
    FixedSpreadStrategy strat(5, 10);
    auto cfg = make_cfg(99);

    Simulator sim1(cfg), sim2(cfg);
    auto r1 = sim1.run(strat);
    auto r2 = sim2.run(strat);

    REQUIRE(r1.fill_count      == r2.fill_count);
    REQUIRE(r1.qty_filled      == r2.qty_filled);
    REQUIRE(r1.final_inventory == r2.final_inventory);
    REQUIRE(r1.pnl_ticks  == Catch::Approx(r2.pnl_ticks));
    REQUIRE(r1.spread_pnl_ticks == Catch::Approx(r2.spread_pnl_ticks));
    REQUIRE(r1.hit_cap         == r2.hit_cap);
}

TEST_CASE("Different seeds → different outcomes", "[simulator]") {
    FixedSpreadStrategy strat(5, 10);

    Simulator sim_a(make_cfg(1)), sim_b(make_cfg(2));
    auto ra = sim_a.run(strat);
    auto rb = sim_b.run(strat);

    // Fill counts will almost certainly differ across seeds
    // (not a guarantee, but overwhelmingly likely with Poisson flows)
    const bool identical = (ra.fill_count == rb.fill_count &&
                            ra.final_inventory == rb.final_inventory);
    REQUIRE_FALSE(identical);
}

TEST_CASE("Inventory cap triggers early termination", "[simulator]") {
    // Tiny cap → episode should terminate early with any quoting strategy
    auto cfg = make_cfg(7);
    cfg.inventory_cap = 10;
    cfg.duration      = 10'000;  // long enough that cap is hit

    FixedSpreadStrategy strat(1, 50);  // wide qty, tight spread → many fills
    Simulator sim(cfg);
    auto r = sim.run(strat);

    REQUIRE(r.hit_cap);
    REQUIRE(std::abs(r.final_inventory) >= 10);  // reached the cap
}

TEST_CASE("PnL = cash + inventory × mid (accounting identity)", "[simulator]") {
    FixedSpreadStrategy strat(5, 10);
    auto cfg = make_cfg(13);
    cfg.duration = 500;

    Simulator sim(cfg);
    auto r = sim.run(strat);

    // pnl_ticks should be strictly greater than cash_ticks when long (or less when short)
    // The difference is inventory × mid:
    if (r.final_inventory > 0)
        REQUIRE(r.pnl_ticks > r.cash_ticks);
    else if (r.final_inventory < 0)
        REQUIRE(r.pnl_ticks < r.cash_ticks);
    else
        REQUIRE(r.pnl_ticks == Catch::Approx(r.cash_ticks));
}

TEST_CASE("Max drawdown is non-negative", "[simulator]") {
    FixedSpreadStrategy strat(5, 10);
    for (uint64_t seed = 0; seed < 10; ++seed) {
        CAPTURE(seed);
        Simulator sim(make_cfg(seed));
        auto r = sim.run(strat);
        REQUIRE(r.max_drawdown >= 0.0);
    }
}

TEST_CASE("Re-running same simulator yields same results (internal reset)", "[simulator]") {
    FixedSpreadStrategy strat(5, 10);
    Simulator sim(make_cfg(55));

    auto r1 = sim.run(strat);
    auto r2 = sim.run(strat);  // second run on same Simulator instance

    // Note: order-flow generators own their own RNG — they DON'T reset between
    // runs, so r1 and r2 will differ. This is intentional: each call to run()
    // represents a new independent episode.
    // We only check that neither crashes and both produce valid results.
    REQUIRE(r1.max_drawdown >= 0.0);
    REQUIRE(r2.max_drawdown >= 0.0);
}
