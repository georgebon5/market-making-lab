#pragma once
#include <cstdint>

namespace mml {

using Price   = int64_t;   // 1 unit = 1 tick (e.g. 0.01 EUR)
using Qty     = int64_t;
using OrderId = uint64_t;
using Time    = int64_t;   // logical event counter

enum class Side      : uint8_t { Buy, Sell };
enum class OrderType : uint8_t { Limit, Market };

struct Order {
    OrderId   id        = 0;
    Side      side      = Side::Buy;
    OrderType type      = OrderType::Limit;
    Price     price     = 0;      // ignored for Market
    Qty       qty       = 0;      // original quantity
    Qty       remaining = 0;      // decremented on fill; caller sets = qty
    Time      time      = 0;      // arrival time for price-time priority
    uint32_t  trader_id = 0;
};

struct Fill {
    OrderId passive_id    = 0;    // maker (resting order)
    OrderId aggressive_id = 0;   // taker (incoming order)
    Price   price         = 0;   // execution price = passive order's price
    Qty     qty           = 0;
    Time    time          = 0;
    Side    aggressor_side = Side::Buy;
};

} // namespace mml
