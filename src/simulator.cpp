#include "mml/simulator.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace mml {

// ── C++17/20 overloaded visitor helper ───────────────────────────────────────
template<class... Ts> struct overloaded : Ts... { using Ts::operator()...; };
template<class... Ts> overloaded(Ts...) -> overloaded<Ts...>;

// ── Constructor ───────────────────────────────────────────────────────────────

Simulator::Simulator(const SimConfig& cfg)
    : cfg_(cfg)
    // Each source seeded from master XOR a distinct constant → independent streams.
    , noise_   (cfg.seed ^ 0xABCD1234ULL, cfg.flow)
    , informed_(cfg.seed ^ 0xDEADBEEFULL, cfg.flow)
    , news_    (cfg.seed ^ 0xCAFEBABEULL, cfg.flow)
{}

// ── Helpers ───────────────────────────────────────────────────────────────────

void Simulator::push(EventPayload p, Time t) {
    pq_.push(Event{t, new_seq(), std::move(p)});
}

Price Simulator::compute_mid() const {
    const auto bb = book_.best_bid();
    const auto ba = book_.best_ask();
    // Only use a one-sided book as mid when it differs little from last known mid.
    // A one-sided book that's far from last_mid_ means MM's skewed quotes have
    // distorted it — fall back to last_mid_ to prevent rolling_vol explosion.
    if (bb && ba) return (*bb + *ba) / 2;
    if (bb && std::abs(*bb - last_mid_) < last_mid_ / 2) return *bb;
    if (ba && std::abs(*ba - last_mid_) < last_mid_ / 2) return *ba;
    return last_mid_;
}

void Simulator::update_mid(Price mid) {
    mid_hist_.push_back(mid);
    if (static_cast<int>(mid_hist_.size()) > VOL_WINDOW)
        mid_hist_.pop_front();

    if (mid_hist_.size() < 2) { rolling_vol_ = 0.0; last_mid_ = mid; return; }

    // Rolling std-dev of first differences
    const int n = static_cast<int>(mid_hist_.size()) - 1;
    double sum = 0.0, sum2 = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = mid_hist_[i + 1] - mid_hist_[i];
        sum  += d;
        sum2 += d * d;
    }
    const double mean = sum / n;
    rolling_vol_ = std::sqrt(std::max(0.0, sum2 / n - mean * mean));
    last_mid_ = mid;
}

double Simulator::current_pnl() const {
    return mm_cash_ + mm_inventory_ * static_cast<double>(compute_mid());
}

// ── Fill accounting ───────────────────────────────────────────────────────────

void Simulator::on_mm_fill(const Fill& fill, bool is_maker, bool is_informed) {
    const bool mm_sold = is_maker
        ? (fill.aggressor_side == Side::Buy)   // MM passive sell
        : (fill.aggressor_side == Side::Sell);  // MM aggressive buy... shouldn't happen

    if (mm_sold) {
        mm_cash_      += static_cast<double>(fill.price) * fill.qty;
        mm_inventory_ -= fill.qty;
    } else {
        mm_cash_      -= static_cast<double>(fill.price) * fill.qty;
        mm_inventory_ += fill.qty;
    }

    // Fee/rebate applied to notional
    const double notional = static_cast<double>(fill.price) * fill.qty;
    const double fee = is_maker ? cfg_.maker_rebate * notional
                                : -cfg_.taker_fee   * notional;
    mm_cash_  += fee;
    fee_pnl_  += fee;

    // Spread PnL: revenue from quoting (positive = good for MM)
    const Price mid = compute_mid();
    const double sp = mm_sold
        ? static_cast<double>(fill.price - mid)
        : static_cast<double>(mid - fill.price);
    spread_pnl_ += sp * fill.qty;

    // Adverse selection: cost of trading against someone who knows true value
    if (is_informed) {
        const double adv = mm_sold
            ? static_cast<double>(true_value_ - fill.price) * fill.qty  // sold too cheap
            : static_cast<double>(fill.price - true_value_) * fill.qty; // bought too dear
        adv_selection_ += adv;
    }

    ++fill_count_;
    qty_filled_ += fill.qty;

    // Running drawdown
    const double pnl = current_pnl();
    if (pnl > peak_pnl_) peak_pnl_ = pnl;
    const double dd = peak_pnl_ - pnl;
    if (dd > max_drawdown_) max_drawdown_ = dd;

    pending_fills_.push_back(fill);

    if (std::abs(mm_inventory_) > cfg_.inventory_cap) hit_cap_ = true;
}

// ── Event processors ──────────────────────────────────────────────────────────

void Simulator::process_noise(Time t) {
    const Price mid = compute_mid();
    Order o = noise_.make(new_flow_id(), t, mid);
    auto fills = book_.add(o);

    for (const auto& f : fills) {
        if (mm_live_.count(f.passive_id)) {
            on_mm_fill(f, /*is_maker=*/true);
            if (!book_.contains(f.passive_id)) mm_live_.erase(f.passive_id);
        }
    }

    update_mid(compute_mid());
    push(EvNoiseArrival{}, noise_.next_arrival(t));
}

void Simulator::process_informed(Time t) {
    const auto bb = book_.best_bid();
    const auto ba = book_.best_ask();
    auto maybe = informed_.make(new_flow_id(), t,
                                bb.value_or(0), ba.value_or(0), true_value_);
    if (maybe) {
        auto fills = book_.add(*maybe);
        for (const auto& f : fills) {
            if (mm_live_.count(f.passive_id)) {
                on_mm_fill(f, /*is_maker=*/true, /*is_informed=*/true);
                if (!book_.contains(f.passive_id)) mm_live_.erase(f.passive_id);
            }
        }
        update_mid(compute_mid());
    }
    push(EvInformedArrival{}, informed_.next_arrival(t));
}

void Simulator::process_news(Time t, Price delta) {
    true_value_ = std::max(Price{1}, true_value_ + delta);
    push(EvNewsJump{news_.delta()}, news_.next_jump(t));
}

void Simulator::process_strategy_order(const Order& order) {
    // Drop orders cancelled while in-flight (strategy cancelled before latency expired).
    if (cancelled_in_flight_.erase(order.id)) return;

    auto fills = book_.add(order);

    // Compute qty filled as aggressor (MM crossed the book — taker, not maker).
    for (const auto& f : fills) {
        if (f.aggressive_id == order.id) {
            on_mm_fill(f, /*is_maker=*/false);
        }
    }

    // If any qty rested in the book, track the order.
    Qty filled_as_aggressor = 0;
    for (const auto& f : fills) {
        if (f.aggressive_id == order.id) filled_as_aggressor += f.qty;
    }
    if (order.type == OrderType::Limit && filled_as_aggressor < order.qty) {
        mm_live_[order.id] = order.side;
    }
}

void Simulator::process_wakeup(Time t, IStrategy& strategy,
                               std::vector<OrderId>& live_ids) {
    update_mid(compute_mid());

    MarketState state;
    state.best_bid    = book_.best_bid().value_or(0);
    state.best_ask    = book_.best_ask().value_or(0);
    state.inventory   = mm_inventory_;
    state.cash_ticks  = mm_cash_;
    state.depth.bids  = book_.bid_levels(cfg_.depth_levels);
    state.depth.asks  = book_.ask_levels(cfg_.depth_levels);
    state.recent_fills = std::move(pending_fills_);
    pending_fills_    = {};
    state.rolling_vol = rolling_vol_;
    state.time        = t;
    state.episode_len = cfg_.duration;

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
                if (!book_.cancel(c.id)) {
                    // Order not in book yet — might still be in-flight.
                    cancelled_in_flight_.insert(c.id);
                }
                mm_live_.erase(c.id);
                live_ids.erase(std::remove(live_ids.begin(), live_ids.end(), c.id),
                               live_ids.end());
            },
        }, action);
    }

    push(EvStrategyWakeup{}, t + cfg_.wakeup_every);
}

// ── Main loop ─────────────────────────────────────────────────────────────────

EpisodeResult Simulator::run(IStrategy& strategy) {
    book_.clear();
    pq_                   = PQ{};
    true_value_           = cfg_.mid0;
    last_mid_             = cfg_.mid0;
    mm_cash_              = 0.0;
    mm_inventory_         = 0;
    hit_cap_              = false;
    mm_live_.clear();
    cancelled_in_flight_.clear();
    flow_id_              = 1;
    mm_id_                = MM_ID_BASE;
    seq_                  = 0;
    peak_pnl_             = 0.0;
    max_drawdown_         = 0.0;
    spread_pnl_           = 0.0;
    adv_selection_        = 0.0;
    fee_pnl_              = 0.0;
    fill_count_           = 0;
    qty_filled_           = 0;
    mid_hist_.clear();
    rolling_vol_          = 0.0;
    pending_fills_.clear();

    std::vector<OrderId> live_ids;

    strategy.on_episode_start(cfg_.mid0, cfg_.duration);

    push(EvStrategyWakeup{},    0);
    push(EvNoiseArrival{},      noise_.next_arrival(0));
    push(EvInformedArrival{},   informed_.next_arrival(0));
    push(EvNewsJump{news_.delta()}, news_.next_jump(0));

    while (!pq_.empty()) {
        Event ev = pq_.top();
        pq_.pop();
        if (ev.time > cfg_.duration) break;

        std::visit(overloaded{
            [&](EvNoiseArrival)       { process_noise(ev.time); },
            [&](EvInformedArrival)    { process_informed(ev.time); },
            [&](EvNewsJump& j)        { process_news(ev.time, j.delta); },
            [&](EvStrategyOrder& so)  { process_strategy_order(so.order); },
            [&](EvStrategyWakeup)     { process_wakeup(ev.time, strategy, live_ids); },
        }, ev.payload);

        if (hit_cap_) break;
    }

    return make_result();
}

EpisodeResult Simulator::make_result() const {
    const double pnl = mm_cash_ + mm_inventory_ * static_cast<double>(compute_mid());
    EpisodeResult r{};
    r.pnl_ticks           = pnl;
    r.cash_ticks          = mm_cash_;
    r.final_inventory     = mm_inventory_;
    r.fill_count          = fill_count_;
    r.qty_filled          = qty_filled_;
    r.max_drawdown        = max_drawdown_;
    r.spread_pnl_ticks    = spread_pnl_;
    r.adv_selection_ticks = adv_selection_;
    r.fee_pnl_ticks       = fee_pnl_;
    r.hit_cap             = hit_cap_;
    return r;
}

} // namespace mml
