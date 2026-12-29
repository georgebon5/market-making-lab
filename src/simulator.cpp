#include "mml/simulator.hpp"
#include <algorithm>

namespace mml {

template<class... Ts> struct overloaded : Ts... { using Ts::operator()...; };
template<class... Ts> overloaded(Ts...) -> overloaded<Ts...>;

// ── Constructor ───────────────────────────────────────────────────────────────

Simulator::Simulator(const SimConfig& cfg) : SimBase(cfg) {}

// ── process_wakeup ────────────────────────────────────────────────────────────

void Simulator::process_wakeup(Time t, IStrategy& strategy,
                               std::vector<OrderId>& live_ids) {
    update_mid(compute_mid());

    MarketState state;
    state.best_bid     = book_.best_bid().value_or(0);
    state.best_ask     = book_.best_ask().value_or(0);
    state.inventory    = mm_inventory_;
    state.cash_ticks   = mm_cash_;
    state.depth.bids   = book_.bid_levels(cfg_.depth_levels);
    state.depth.asks   = book_.ask_levels(cfg_.depth_levels);
    state.recent_fills = std::move(pending_fills_);
    pending_fills_     = {};
    state.rolling_vol  = rolling_vol_;
    state.time         = t;
    state.episode_len  = cfg_.duration;

    auto actions = strategy.on_wakeup(state, live_ids);

    for (auto& action : actions) {
        std::visit(overloaded{
            [&](const ActionSubmit& s) {
                Order o{};
                o.id        = new_mm_id();
                o.side      = s.side;
                o.type      = OrderType::Limit;
                o.price     = s.price;
                o.qty       = s.qty;
                o.remaining = s.qty;
                o.time      = t + cfg_.order_latency;
                o.trader_id = 2;
                live_ids.push_back(o.id);
                push(EvStrategyOrder{o}, t + cfg_.order_latency);
            },
            [&](const ActionCancel& c) {
                if (!book_.cancel(c.id))
                    cancelled_in_flight_.insert(c.id);
                mm_live_.erase(c.id);
                live_ids.erase(std::remove(live_ids.begin(), live_ids.end(), c.id),
                               live_ids.end());
            },
        }, action);
    }

    push(EvStrategyWakeup{}, t + cfg_.wakeup_every);
}

// ── run ───────────────────────────────────────────────────────────────────────

EpisodeResult Simulator::run(IStrategy& strategy) {
    base_reset(cfg_.seed);

    std::vector<OrderId> live_ids;
    strategy.on_episode_start(cfg_.mid0, cfg_.duration);

    push(EvStrategyWakeup{},            0);
    push(EvNoiseArrival{},              noise_.next_arrival(0));
    push(EvInformedArrival{},           informed_.next_arrival(0));
    push(EvNewsJump{news_.delta()},     news_.next_jump(0));

    while (!pq_.empty()) {
        Event ev = pq_.top(); pq_.pop();
        if (ev.time > cfg_.duration) break;

        std::visit(overloaded{
            [&](EvNoiseArrival)      { process_noise(ev.time); },
            [&](EvInformedArrival)   { process_informed(ev.time); },
            [&](EvNewsJump& j)       { process_news(ev.time, j.delta); },
            [&](EvStrategyOrder& so) { process_strategy_order(so.order); },
            [&](EvStrategyWakeup)    { process_wakeup(ev.time, strategy, live_ids); },
        }, ev.payload);

        if (hit_cap_) break;
    }

    return make_result();
}

} // namespace mml
