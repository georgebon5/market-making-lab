#pragma once
#include "types.hpp"
#include <cstdint>
#include <variant>

namespace mml {

// ── Event payloads ────────────────────────────────────────────────────────────

struct EvNoiseArrival    {};               // noise trader turn
struct EvInformedArrival {};               // informed trader turn (checks V vs book)
struct EvNewsJump        { Price delta; }; // true value shifts by delta
struct EvStrategyOrder   { Order order; }; // MM order arrives after latency
struct EvStrategyWakeup  {};               // strategy's periodic decision point

using EventPayload = std::variant<
    EvNoiseArrival, EvInformedArrival,
    EvNewsJump, EvStrategyOrder, EvStrategyWakeup
>;

// ── Event ─────────────────────────────────────────────────────────────────────

struct Event {
    Time         time = 0;
    uint64_t     seq  = 0;   // monotone counter, tiebreaker within same tick
    EventPayload payload;
};

// Min-heap comparator: earlier time = higher priority; seq breaks ties.
struct EventCmp {
    bool operator()(const Event& a, const Event& b) const noexcept {
        return a.time != b.time ? a.time > b.time : a.seq > b.seq;
    }
};

} // namespace mml
