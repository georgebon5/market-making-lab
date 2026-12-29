#include <catch2/catch_test_macros.hpp>
#include "mml/order_book.hpp"

using namespace mml;

static Order make_limit(OrderId id, Side side, Price price, Qty qty, Time t = 0) {
    Order o{};
    o.id = id; o.side = side; o.type = OrderType::Limit;
    o.price = price; o.qty = qty; o.remaining = qty; o.time = t;
    return o;
}

static Order make_market(OrderId id, Side side, Qty qty, Time t = 0) {
    Order o{};
    o.id = id; o.side = side; o.type = OrderType::Market;
    o.qty = qty; o.remaining = qty; o.time = t;
    return o;
}

// ── Empty book ────────────────────────────────────────────────────────────────

TEST_CASE("Empty book has no best prices", "[book]") {
    LimitOrderBook book;
    REQUIRE_FALSE(book.best_bid().has_value());
    REQUIRE_FALSE(book.best_ask().has_value());
    REQUIRE_FALSE(book.spread().has_value());
    REQUIRE(book.total_bid_qty() == 0);
    REQUIRE(book.total_ask_qty() == 0);
    REQUIRE(book.order_count() == 0);
}

// ── Resting orders ────────────────────────────────────────────────────────────

TEST_CASE("Single resting bid", "[book]") {
    LimitOrderBook book;
    book.add(make_limit(1, Side::Buy, 100, 10));
    REQUIRE(book.best_bid() == 100);
    REQUIRE_FALSE(book.best_ask().has_value());
    REQUIRE(book.total_bid_qty() == 10);
    REQUIRE(book.order_count() == 1);
}

TEST_CASE("Single resting ask", "[book]") {
    LimitOrderBook book;
    book.add(make_limit(1, Side::Sell, 105, 5));
    REQUIRE(book.best_ask() == 105);
    REQUIRE(book.total_ask_qty() == 5);
}

TEST_CASE("Spread = ask − bid", "[book]") {
    LimitOrderBook book;
    book.add(make_limit(1, Side::Buy,  100, 10));
    book.add(make_limit(2, Side::Sell, 105, 10));
    REQUIRE(book.spread() == 5);
}

// ── Price priority ────────────────────────────────────────────────────────────

TEST_CASE("Best bid is highest price", "[priority]") {
    LimitOrderBook book;
    book.add(make_limit(1, Side::Buy, 100, 10));
    book.add(make_limit(2, Side::Buy, 102, 5));
    book.add(make_limit(3, Side::Buy, 101, 7));
    REQUIRE(book.best_bid() == 102);
}

TEST_CASE("Best ask is lowest price", "[priority]") {
    LimitOrderBook book;
    book.add(make_limit(1, Side::Sell, 105, 10));
    book.add(make_limit(2, Side::Sell, 103, 5));
    book.add(make_limit(3, Side::Sell, 104, 7));
    REQUIRE(book.best_ask() == 103);
}

// ── Matching ──────────────────────────────────────────────────────────────────

TEST_CASE("Buy limit at ask price: exact fill", "[matching]") {
    LimitOrderBook book;
    book.add(make_limit(1, Side::Sell, 100, 10));
    auto fills = book.add(make_limit(2, Side::Buy, 100, 10));

    REQUIRE(fills.size() == 1);
    REQUIRE(fills[0].price         == 100);
    REQUIRE(fills[0].qty           == 10);
    REQUIRE(fills[0].passive_id    == 1);
    REQUIRE(fills[0].aggressive_id == 2);
    REQUIRE(fills[0].aggressor_side == Side::Buy);
    REQUIRE(book.total_ask_qty() == 0);
    REQUIRE(book.total_bid_qty() == 0);
    REQUIRE(book.order_count()   == 0);
}

TEST_CASE("Price improvement: buy limit above ask fills at ask price", "[matching]") {
    LimitOrderBook book;
    book.add(make_limit(1, Side::Sell, 100, 10));
    auto fills = book.add(make_limit(2, Side::Buy, 110, 10));

    REQUIRE(fills.size() == 1);
    REQUIRE(fills[0].price == 100);  // passive price, not aggressor limit
}

TEST_CASE("Partial fill: aggressor larger than passive", "[matching]") {
    LimitOrderBook book;
    book.add(make_limit(1, Side::Sell, 100, 5));
    auto fills = book.add(make_limit(2, Side::Buy, 100, 10));

    REQUIRE(fills.size() == 1);
    REQUIRE(fills[0].qty == 5);
    REQUIRE(book.total_ask_qty() == 0);
    REQUIRE(book.total_bid_qty() == 5);   // remainder rests as bid
}

TEST_CASE("Partial fill: passive larger than aggressor", "[matching]") {
    LimitOrderBook book;
    book.add(make_limit(1, Side::Sell, 100, 10));
    auto fills = book.add(make_limit(2, Side::Buy, 100, 4));

    REQUIRE(fills.size() == 1);
    REQUIRE(fills[0].qty == 4);
    REQUIRE(book.total_ask_qty() == 6);   // 6 units remain resting
    REQUIRE(book.total_bid_qty() == 0);
}

TEST_CASE("Market buy sweeps multiple ask levels", "[matching]") {
    LimitOrderBook book;
    book.add(make_limit(1, Side::Sell, 100, 5));
    book.add(make_limit(2, Side::Sell, 101, 5));
    book.add(make_limit(3, Side::Sell, 102, 5));
    auto fills = book.add(make_market(10, Side::Buy, 12));

    REQUIRE(fills.size() == 3);
    REQUIRE(fills[0].price == 100); REQUIRE(fills[0].qty == 5);
    REQUIRE(fills[1].price == 101); REQUIRE(fills[1].qty == 5);
    REQUIRE(fills[2].price == 102); REQUIRE(fills[2].qty == 2);
    REQUIRE(book.total_ask_qty() == 3);
}

TEST_CASE("Market order against empty book: no fills", "[matching]") {
    LimitOrderBook book;
    auto fills = book.add(make_market(1, Side::Buy, 10));
    REQUIRE(fills.empty());
    REQUIRE(book.total_bid_qty() == 0);
}

TEST_CASE("Buy limit below best ask: rests without matching", "[matching]") {
    LimitOrderBook book;
    book.add(make_limit(1, Side::Sell, 105, 10));
    auto fills = book.add(make_limit(2, Side::Buy, 100, 10));

    REQUIRE(fills.empty());
    REQUIRE(book.best_bid() == 100);
    REQUIRE(book.total_bid_qty() == 10);
}

// ── Time priority ─────────────────────────────────────────────────────────────

TEST_CASE("Time priority: earlier order fills first at same price", "[priority]") {
    LimitOrderBook book;
    book.add(make_limit(1, Side::Sell, 100, 5, /*time=*/1));
    book.add(make_limit(2, Side::Sell, 100, 5, /*time=*/2));
    auto fills = book.add(make_market(10, Side::Buy, 5));

    REQUIRE(fills.size() == 1);
    REQUIRE(fills[0].passive_id == 1);  // older order filled first
}

TEST_CASE("Price beats time: later order at better price fills first", "[priority]") {
    LimitOrderBook book;
    book.add(make_limit(1, Side::Sell, 101, 5, /*time=*/1));
    book.add(make_limit(2, Side::Sell, 100, 5, /*time=*/2));  // later but cheaper
    auto fills = book.add(make_market(10, Side::Buy, 5));

    REQUIRE(fills.size() == 1);
    REQUIRE(fills[0].passive_id == 2);
    REQUIRE(fills[0].price      == 100);
}

// ── Cancel ────────────────────────────────────────────────────────────────────

TEST_CASE("Cancel resting bid removes it from book", "[cancel]") {
    LimitOrderBook book;
    book.add(make_limit(1, Side::Buy, 100, 10));
    REQUIRE(book.cancel(1) == true);
    REQUIRE(book.total_bid_qty() == 0);
    REQUIRE_FALSE(book.best_bid().has_value());
    REQUIRE(book.order_count() == 0);
}

TEST_CASE("Cancel resting ask removes it from book", "[cancel]") {
    LimitOrderBook book;
    book.add(make_limit(1, Side::Sell, 105, 10));
    REQUIRE(book.cancel(1) == true);
    REQUIRE(book.total_ask_qty() == 0);
}

TEST_CASE("Cancel non-existent order returns false", "[cancel]") {
    LimitOrderBook book;
    REQUIRE(book.cancel(999) == false);
}

TEST_CASE("Cancel already-fully-matched order returns false", "[cancel]") {
    LimitOrderBook book;
    book.add(make_limit(1, Side::Sell, 100, 10));
    book.add(make_limit(2, Side::Buy, 100, 10));
    REQUIRE(book.cancel(1) == false);
}

TEST_CASE("Cancel partially-filled order removes remainder", "[cancel]") {
    LimitOrderBook book;
    book.add(make_limit(1, Side::Sell, 100, 10));
    book.add(make_limit(2, Side::Buy, 100, 4));  // fills 4, leaves 6 on ask
    REQUIRE(book.total_ask_qty() == 6);
    REQUIRE(book.cancel(1) == true);
    REQUIRE(book.total_ask_qty() == 0);
}

// ── Depth ─────────────────────────────────────────────────────────────────────

TEST_CASE("Depth reports levels shallow-to-deep", "[depth]") {
    LimitOrderBook book;
    book.add(make_limit(1, Side::Buy,  100, 10));
    book.add(make_limit(2, Side::Buy,   99,  5));
    book.add(make_limit(3, Side::Sell, 101,  8));
    book.add(make_limit(4, Side::Sell, 102,  3));

    auto bids = book.bid_levels(5);
    REQUIRE(bids.size() == 2);
    REQUIRE(bids[0] == std::make_pair(Price{100}, Qty{10}));
    REQUIRE(bids[1] == std::make_pair(Price{ 99}, Qty{ 5}));

    auto asks = book.ask_levels(5);
    REQUIRE(asks[0] == std::make_pair(Price{101}, Qty{8}));
    REQUIRE(asks[1] == std::make_pair(Price{102}, Qty{3}));
}

TEST_CASE("Depth respects level limit", "[depth]") {
    LimitOrderBook book;
    for (int i = 0; i < 10; ++i)
        book.add(make_limit(i, Side::Buy, 100 - i, 1));
    REQUIRE(book.bid_levels(3).size() == 3);
}

// ── Invariant ─────────────────────────────────────────────────────────────────

TEST_CASE("Book is never crossed after matching", "[invariant]") {
    LimitOrderBook book;
    book.add(make_limit(1, Side::Sell, 100, 10));
    book.add(make_limit(2, Side::Buy, 100, 10));
    REQUIRE_FALSE(book.is_crossed());
}

TEST_CASE("Non-crossing orders do not trigger is_crossed", "[invariant]") {
    LimitOrderBook book;
    book.add(make_limit(1, Side::Buy,  99, 10));
    book.add(make_limit(2, Side::Sell, 101, 10));
    REQUIRE_FALSE(book.is_crossed());
    REQUIRE(book.spread() == 2);
}
