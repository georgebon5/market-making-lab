#pragma once
#include "types.hpp"
#include <list>
#include <map>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mml {

// Price-time priority limit order book.
// Prices are integer ticks; no floating-point arithmetic.
class LimitOrderBook {
public:
    // Add a limit or market order.
    // Caller must set order.remaining = order.qty before calling.
    // Returns all fills generated (passive fills listed first per price level).
    std::vector<Fill> add(Order order);

    // Cancel a resting order. Returns true if found and removed.
    bool cancel(OrderId id);

    std::optional<Price> best_bid() const;
    std::optional<Price> best_ask() const;
    std::optional<Price> spread() const;  // ask − bid; nullopt if either side empty

    // Shallow-to-deep price levels. Each entry is {price, total_resting_qty}.
    std::vector<std::pair<Price, Qty>> bid_levels(int levels) const;
    std::vector<std::pair<Price, Qty>> ask_levels(int levels) const;

    // Returns true when best_bid >= best_ask (should never happen after any add/cancel).
    bool is_crossed() const;

    Qty         total_bid_qty()  const;
    Qty         total_ask_qty()  const;
    std::size_t order_count()    const { return order_map_.size(); }
    bool        contains(OrderId id) const { return order_map_.count(id) > 0; }

    void clear();

private:
    using Level   = std::list<Order>;
    using BidBook = std::map<Price, Level, std::greater<Price>>;  // descending
    using AskBook = std::map<Price, Level>;                       // ascending

    BidBook bids_;
    AskBook asks_;

    struct Loc {
        Side           side;
        Price          price;
        Level::iterator it;
    };
    std::unordered_map<OrderId, Loc> order_map_;

    void rest(const Order& order);
};

} // namespace mml
