#include "mml/order_book.hpp"
#include <algorithm>
#include <limits>

namespace mml {

std::vector<Fill> LimitOrderBook::add(Order order) {
    std::vector<Fill> fills;
    fills.reserve(8);

    if (order.side == Side::Buy) {
        const Price limit = (order.type == OrderType::Market)
                            ? std::numeric_limits<Price>::max()
                            : order.price;

        while (order.remaining > 0 && !asks_.empty()) {
            auto level_it = asks_.begin();
            if (level_it->first > limit) break;

            Level& level = level_it->second;
            while (order.remaining > 0 && !level.empty()) {
                Order& passive = level.front();
                const Qty fq   = std::min(order.remaining, passive.remaining);

                fills.push_back({passive.id, order.id,
                                 level_it->first, fq, order.time, Side::Buy});

                order.remaining   -= fq;
                passive.remaining -= fq;

                if (passive.remaining == 0) {
                    order_map_.erase(passive.id);
                    level.pop_front();
                }
            }
            if (level.empty()) asks_.erase(level_it);
        }
    } else {
        const Price limit = (order.type == OrderType::Market)
                            ? std::numeric_limits<Price>::min()
                            : order.price;

        while (order.remaining > 0 && !bids_.empty()) {
            auto level_it = bids_.begin();
            if (level_it->first < limit) break;

            Level& level = level_it->second;
            while (order.remaining > 0 && !level.empty()) {
                Order& passive = level.front();
                const Qty fq   = std::min(order.remaining, passive.remaining);

                fills.push_back({passive.id, order.id,
                                 level_it->first, fq, order.time, Side::Sell});

                order.remaining   -= fq;
                passive.remaining -= fq;

                if (passive.remaining == 0) {
                    order_map_.erase(passive.id);
                    level.pop_front();
                }
            }
            if (level.empty()) bids_.erase(level_it);
        }
    }

    if (order.type == OrderType::Limit && order.remaining > 0) {
        rest(order);
    }
    return fills;
}

void LimitOrderBook::rest(const Order& order) {
    if (order.side == Side::Buy) {
        Level& level = bids_[order.price];
        level.push_back(order);
        order_map_[order.id] = {Side::Buy, order.price, std::prev(level.end())};
    } else {
        Level& level = asks_[order.price];
        level.push_back(order);
        order_map_[order.id] = {Side::Sell, order.price, std::prev(level.end())};
    }
}

bool LimitOrderBook::cancel(OrderId id) {
    auto map_it = order_map_.find(id);
    if (map_it == order_map_.end()) return false;

    const Loc& loc = map_it->second;
    if (loc.side == Side::Buy) {
        auto level_it = bids_.find(loc.price);
        level_it->second.erase(loc.it);
        if (level_it->second.empty()) bids_.erase(level_it);
    } else {
        auto level_it = asks_.find(loc.price);
        level_it->second.erase(loc.it);
        if (level_it->second.empty()) asks_.erase(level_it);
    }
    order_map_.erase(map_it);
    return true;
}

std::optional<Price> LimitOrderBook::best_bid() const {
    if (bids_.empty()) return std::nullopt;
    return bids_.begin()->first;
}

std::optional<Price> LimitOrderBook::best_ask() const {
    if (asks_.empty()) return std::nullopt;
    return asks_.begin()->first;
}

std::optional<Price> LimitOrderBook::spread() const {
    const auto bb = best_bid();
    const auto ba = best_ask();
    if (!bb || !ba) return std::nullopt;
    return *ba - *bb;
}

std::vector<std::pair<Price, Qty>> LimitOrderBook::bid_levels(int levels) const {
    std::vector<std::pair<Price, Qty>> result;
    result.reserve(levels);
    for (const auto& [price, level] : bids_) {
        if (static_cast<int>(result.size()) >= levels) break;
        Qty total = 0;
        for (const auto& o : level) total += o.remaining;
        result.emplace_back(price, total);
    }
    return result;
}

std::vector<std::pair<Price, Qty>> LimitOrderBook::ask_levels(int levels) const {
    std::vector<std::pair<Price, Qty>> result;
    result.reserve(levels);
    for (const auto& [price, level] : asks_) {
        if (static_cast<int>(result.size()) >= levels) break;
        Qty total = 0;
        for (const auto& o : level) total += o.remaining;
        result.emplace_back(price, total);
    }
    return result;
}

bool LimitOrderBook::is_crossed() const {
    const auto bb = best_bid();
    const auto ba = best_ask();
    if (!bb || !ba) return false;
    return *bb >= *ba;
}

Qty LimitOrderBook::total_bid_qty() const {
    Qty total = 0;
    for (const auto& [price, level] : bids_)
        for (const auto& o : level) total += o.remaining;
    return total;
}

Qty LimitOrderBook::total_ask_qty() const {
    Qty total = 0;
    for (const auto& [price, level] : asks_)
        for (const auto& o : level) total += o.remaining;
    return total;
}

void LimitOrderBook::clear() {
    bids_.clear();
    asks_.clear();
    order_map_.clear();
}

} // namespace mml
