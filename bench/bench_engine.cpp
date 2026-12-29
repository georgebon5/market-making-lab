#include "mml/order_book.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <vector>

using namespace mml;
using Clock = std::chrono::high_resolution_clock;
using ns    = std::chrono::nanoseconds;

static int64_t measure_ns(auto fn) {
    auto t0 = Clock::now();
    fn();
    return std::chrono::duration_cast<ns>(Clock::now() - t0).count();
}

static void print_stats(const char* label, std::vector<int64_t>& lat) {
    std::sort(lat.begin(), lat.end());
    const double mean = static_cast<double>(
        std::accumulate(lat.begin(), lat.end(), int64_t{0})) / lat.size();
    const int64_t p50  = lat[lat.size() / 2];
    const int64_t p99  = lat[static_cast<std::size_t>(lat.size() * 0.99)];
    const double  tput = 1e9 / mean;
    std::printf("%-40s  tput=%8.0f ops/s  mean=%6.1f ns  p50=%4lld ns  p99=%5lld ns\n",
                label, tput, mean, (long long)p50, (long long)p99);
}

// ── Scenario A: non-crossing limit orders (insert-heavy) ─────────────────────

static void bench_insert(int N) {
    LimitOrderBook book;
    std::vector<int64_t> lat;
    lat.reserve(N);

    for (int i = 0; i < N; ++i) {
        Order o{};
        o.id        = static_cast<OrderId>(i);
        o.side      = (i % 2 == 0) ? Side::Buy : Side::Sell;
        o.type      = OrderType::Limit;
        o.price     = (i % 2 == 0) ? 9900 - (i % 50) : 10100 + (i % 50);
        o.qty       = 10;
        o.remaining = 10;
        o.time      = i;

        lat.push_back(measure_ns([&]{ book.add(o); }));
    }
    print_stats("insert non-crossing limit orders", lat);
}

// ── Scenario B: market orders against a pre-populated book ───────────────────

static void bench_match(int N) {
    // Pre-populate: 100 ask levels, 10 units each
    LimitOrderBook book;
    for (int i = 0; i < 100; ++i) {
        Order o{};
        o.id = static_cast<OrderId>(i);
        o.side = Side::Sell; o.type = OrderType::Limit;
        o.price = 10000 + i; o.qty = 10; o.remaining = 10; o.time = i;
        book.add(o);
    }

    std::vector<int64_t> lat;
    lat.reserve(N);

    for (int i = 0; i < N; ++i) {
        // Refill the level we're about to consume
        {
            Order refill{};
            refill.id = static_cast<OrderId>(200 + i);
            refill.side = Side::Sell; refill.type = OrderType::Limit;
            refill.price = 10000; refill.qty = 1; refill.remaining = 1;
            refill.time = 1000 + i;
            book.add(refill);
        }

        Order mkt{};
        mkt.id = static_cast<OrderId>(100000 + i);
        mkt.side = Side::Buy; mkt.type = OrderType::Market;
        mkt.qty = 1; mkt.remaining = 1; mkt.time = 1000 + i;

        lat.push_back(measure_ns([&]{ book.add(mkt); }));
    }
    print_stats("market order (1 unit) against populated book", lat);
}

// ── Scenario C: cancel ────────────────────────────────────────────────────────

static void bench_cancel(int N) {
    LimitOrderBook book;
    std::vector<OrderId> ids;
    ids.reserve(N);

    for (int i = 0; i < N; ++i) {
        Order o{};
        o.id = static_cast<OrderId>(i);
        o.side = (i % 2 == 0) ? Side::Buy : Side::Sell;
        o.type = OrderType::Limit;
        o.price = (i % 2 == 0) ? 9900 : 10100;
        o.qty = 1; o.remaining = 1; o.time = i;
        book.add(o);
        ids.push_back(o.id);
    }

    std::vector<int64_t> lat;
    lat.reserve(N);
    for (auto id : ids) {
        lat.push_back(measure_ns([&]{ book.cancel(id); }));
    }
    print_stats("cancel resting order (O(1) lookup)", lat);
}

int main() {
    constexpr int WARMUP = 5'000;
    constexpr int N      = 100'000;

    // Warmup (populate instruction cache)
    bench_insert(WARMUP);

    std::puts("\n=== LimitOrderBook benchmark ===");
    bench_insert(N);
    bench_match(N);
    bench_cancel(N);
    std::puts("");
    std::puts("Note: std::list per price level — cache-unfriendly by design.");
    std::puts("      Throughput is a floor, not a production target.");
}
