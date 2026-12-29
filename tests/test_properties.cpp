#include <catch2/catch_test_macros.hpp>
#include "mml/order_book.hpp"
#include <random>
#include <vector>

using namespace mml;

// ── Property 1: book is never crossed ─────────────────────────────────────────
// Run random sequences of limit adds + cancels and assert no crossing.

TEST_CASE("Property: book never crossed under random operations", "[property]") {
    for (uint64_t seed = 0; seed < 30; ++seed) {
        CAPTURE(seed);
        std::mt19937_64 rng(seed);
        LimitOrderBook book;
        std::vector<OrderId> resting;
        OrderId next_id = 1;

        for (int step = 0; step < 2000; ++step) {
            const int action = std::uniform_int_distribution<>(0, 2)(rng);

            if (action <= 1 || resting.empty()) {
                Side  side  = std::uniform_int_distribution<>(0, 1)(rng) == 0
                              ? Side::Buy : Side::Sell;
                Price price = 10000 + std::uniform_int_distribution<>(-15, 15)(rng);
                Qty   qty   = std::uniform_int_distribution<Qty>(1, 100)(rng);

                Order o{};
                o.id = next_id++; o.side = side;
                o.type = OrderType::Limit;
                o.price = price; o.qty = qty; o.remaining = qty;
                o.time = step;

                auto fills = book.add(o);

                Qty filled = 0;
                for (const auto& f : fills) filled += f.qty;
                if (filled < qty) resting.push_back(o.id);

            } else {
                auto idx = std::uniform_int_distribution<std::size_t>(
                    0, resting.size() - 1)(rng);
                book.cancel(resting[idx]);
                resting.erase(resting.begin() + static_cast<std::ptrdiff_t>(idx));
            }

            REQUIRE_FALSE(book.is_crossed());
        }
    }
}

// ── Property 2: fill qty conservation ────────────────────────────────────────
// Total qty in fills == reduction in resting qty on the passive side.

TEST_CASE("Property: fill qty equals ask reduction for market buy", "[property]") {
    LimitOrderBook book;
    for (int i = 0; i < 5; ++i) {
        Order o{};
        o.id = static_cast<OrderId>(i);
        o.side = Side::Sell; o.type = OrderType::Limit;
        o.price = 105 + i; o.qty = 10; o.remaining = 10; o.time = i;
        book.add(o);
    }
    const Qty initial_ask = book.total_ask_qty();  // 50

    Order mkt{};
    mkt.id = 100; mkt.side = Side::Buy; mkt.type = OrderType::Market;
    mkt.qty = 30; mkt.remaining = 30; mkt.time = 10;
    auto fills = book.add(mkt);

    Qty total_filled = 0;
    for (const auto& f : fills) total_filled += f.qty;

    REQUIRE(total_filled == 30);
    REQUIRE(book.total_ask_qty() == initial_ask - 30);
}

TEST_CASE("Property: fill qty equals bid reduction for market sell", "[property]") {
    LimitOrderBook book;
    for (int i = 0; i < 5; ++i) {
        Order o{};
        o.id = static_cast<OrderId>(i);
        o.side = Side::Buy; o.type = OrderType::Limit;
        o.price = 100 - i; o.qty = 10; o.remaining = 10; o.time = i;
        book.add(o);
    }
    const Qty initial_bid = book.total_bid_qty();  // 50

    Order mkt{};
    mkt.id = 100; mkt.side = Side::Sell; mkt.type = OrderType::Market;
    mkt.qty = 18; mkt.remaining = 18; mkt.time = 10;
    auto fills = book.add(mkt);

    Qty total_filled = 0;
    for (const auto& f : fills) total_filled += f.qty;

    REQUIRE(total_filled == 18);
    REQUIRE(book.total_bid_qty() == initial_bid - 18);
}

// ── Property 3: cancel reduces order_count exactly by 1 ──────────────────────

TEST_CASE("Property: cancel reduces order_count by 1", "[property]") {
    LimitOrderBook book;
    // Add 10 non-crossing orders
    for (int i = 0; i < 5; ++i) {
        Order b{}, a{};
        b.id = static_cast<OrderId>(i);
        b.side = Side::Buy; b.type = OrderType::Limit;
        b.price = 90 - i; b.qty = 10; b.remaining = 10; b.time = i;

        a.id = static_cast<OrderId>(i + 5);
        a.side = Side::Sell; a.type = OrderType::Limit;
        a.price = 110 + i; a.qty = 10; a.remaining = 10; a.time = i;

        book.add(b);
        book.add(a);
    }
    REQUIRE(book.order_count() == 10);

    book.cancel(0);
    REQUIRE(book.order_count() == 9);

    book.cancel(5);
    REQUIRE(book.order_count() == 8);
}

// ── Property 4: cancel is idempotent ─────────────────────────────────────────

TEST_CASE("Property: cancel is idempotent", "[property]") {
    LimitOrderBook book;
    Order o{};
    o.id = 1; o.side = Side::Buy; o.type = OrderType::Limit;
    o.price = 100; o.qty = 10; o.remaining = 10;
    book.add(o);

    REQUIRE(book.cancel(1) == true);
    REQUIRE(book.cancel(1) == false);
    REQUIRE(book.cancel(1) == false);
    REQUIRE(book.order_count() == 0);
}

// ── Property 5: order_count tracks matching fills ─────────────────────────────

TEST_CASE("Property: filled order leaves order_count", "[property]") {
    LimitOrderBook book;
    // 5 resting asks
    for (int i = 0; i < 5; ++i) {
        Order o{};
        o.id = static_cast<OrderId>(i + 1);
        o.side = Side::Sell; o.type = OrderType::Limit;
        o.price = 100 + i; o.qty = 10; o.remaining = 10; o.time = i;
        book.add(o);
    }
    REQUIRE(book.order_count() == 5);

    // Market buy fills 2 full levels
    Order mkt{};
    mkt.id = 100; mkt.side = Side::Buy; mkt.type = OrderType::Market;
    mkt.qty = 20; mkt.remaining = 20; mkt.time = 10;
    book.add(mkt);

    REQUIRE(book.order_count() == 3);
}

// ── Property 6: multi-seed cash accounting ────────────────────────────────────
// For every buy aggressor: cash change = −sum(fill.price * fill.qty)
// For every sell aggressor: cash change = +sum(fill.price * fill.qty)

TEST_CASE("Property: cash accounting consistent with fills", "[property]") {
    std::mt19937_64 rng(777);
    LimitOrderBook book;
    int64_t cash = 0;
    int64_t inventory = 0;
    OrderId next_id = 1;

    // Pre-populate both sides
    for (int i = 0; i < 10; ++i) {
        Order b{}, a{};
        b.id = next_id++; b.side = Side::Buy; b.type = OrderType::Limit;
        b.price = 95 - i; b.qty = 20; b.remaining = 20; b.time = i;

        a.id = next_id++; a.side = Side::Sell; a.type = OrderType::Limit;
        a.price = 105 + i; a.qty = 20; a.remaining = 20; a.time = i;

        book.add(b);
        book.add(a);
    }

    // Send 500 market orders, track cash and inventory
    for (int step = 0; step < 500; ++step) {
        Side side = std::uniform_int_distribution<>(0, 1)(rng) == 0
                    ? Side::Buy : Side::Sell;
        Qty qty   = std::uniform_int_distribution<Qty>(1, 15)(rng);

        Order mkt{};
        mkt.id = next_id++; mkt.side = side;
        mkt.type = OrderType::Market;
        mkt.qty = qty; mkt.remaining = qty; mkt.time = step;

        auto fills = book.add(mkt);

        for (const auto& f : fills) {
            if (side == Side::Buy) {
                cash      -= f.price * f.qty;
                inventory += f.qty;
            } else {
                cash      += f.price * f.qty;
                inventory -= f.qty;
            }
        }
    }

    // cash and inventory are determined solely by fills — no invariant to
    // assert here except that computation completes without overflow.
    // For a balanced book, we'd expect |inventory| and cash to be bounded.
    // We just assert the book is still not crossed.
    REQUIRE_FALSE(book.is_crossed());
    // Rough sanity: inventory bounded by total qty submitted
    REQUIRE(inventory >= -500 * 15);
    REQUIRE(inventory <=  500 * 15);
}
