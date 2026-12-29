#include "mml/sim_base.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace mml {

template<class... Ts> struct overloaded : Ts... { using Ts::operator()...; };
template<class... Ts> overloaded(Ts...) -> overloaded<Ts...>;

// ── Constructor ───────────────────────────────────────────────────────────────

SimBase::SimBase(const SimConfig& cfg)
    : cfg_(cfg)
    , noise_   (cfg.seed ^ 0xABCD1234ULL, cfg.flow)
    , informed_(cfg.seed ^ 0xDEADBEEFULL, cfg.flow)
    , news_    (cfg.seed ^ 0xCAFEBABEULL, cfg.flow)
{}

// ── base_reset ────────────────────────────────────────────────────────────────

void SimBase::base_reset(uint64_t seed) {
    book_.clear();
    pq_                = PQ{};
    true_value_        = cfg_.mid0;
    last_mid_          = cfg_.mid0;
    mm_cash_           = 0.0;
    mm_inventory_      = 0;
    hit_cap_           = false;
    mm_live_.clear();
    cancelled_in_flight_.clear();
    flow_id_           = 1;
    mm_id_             = MM_ID_BASE;
    seq_               = 0;
    peak_pnl_          = 0.0;
    max_drawdown_      = 0.0;
    spread_pnl_        = 0.0;
    adv_selection_     = 0.0;
    fee_pnl_           = 0.0;
    fill_count_        = 0;
    qty_filled_        = 0;
    mid_hist_.clear();
    rolling_vol_       = 0.0;
    pending_fills_.clear();

    // Re-seed order-flow generators for this episode.
    noise_    = NoiseTrader   (seed ^ 0xABCD1234ULL, cfg_.flow);
    informed_ = InformedTrader(seed ^ 0xDEADBEEFULL, cfg_.flow);
    news_     = NewsProcess   (seed ^ 0xCAFEBABEULL, cfg_.flow);
}

// ── Helpers ───────────────────────────────────────────────────────────────────

void SimBase::push(EventPayload p, Time t) {
    pq_.push(Event{t, new_seq(), std::move(p)});
}

Price SimBase::compute_mid() const {
    const auto bb = book_.best_bid();
    const auto ba = book_.best_ask();
    if (bb && ba) return (*bb + *ba) / 2;
    if (bb && std::abs(*bb - last_mid_) < last_mid_ / 2) return *bb;
    if (ba && std::abs(*ba - last_mid_) < last_mid_ / 2) return *ba;
    return last_mid_;
}

void SimBase::update_mid(Price mid) {
    mid_hist_.push_back(mid);
    if (static_cast<int>(mid_hist_.size()) > VOL_WINDOW)
        mid_hist_.pop_front();

    if (mid_hist_.size() < 2) { rolling_vol_ = 0.0; last_mid_ = mid; return; }

    const int n = static_cast<int>(mid_hist_.size()) - 1;
    double sum = 0.0, sum2 = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = mid_hist_[i + 1] - mid_hist_[i];
        sum  += d;
        sum2 += d * d;
    }
    rolling_vol_ = std::sqrt(std::max(0.0, sum2 / n - (sum / n) * (sum / n)));
    last_mid_ = mid;
}

double SimBase::current_pnl() const {
    return mm_cash_ + mm_inventory_ * static_cast<double>(compute_mid());
}

// ── Fill accounting ───────────────────────────────────────────────────────────

void SimBase::on_mm_fill(const Fill& fill, bool is_maker, bool is_informed) {
    const bool mm_sold = is_maker
        ? (fill.aggressor_side == Side::Buy)
        : (fill.aggressor_side == Side::Sell);

    if (mm_sold) {
        mm_cash_      += static_cast<double>(fill.price) * fill.qty;
        mm_inventory_ -= fill.qty;
    } else {
        mm_cash_      -= static_cast<double>(fill.price) * fill.qty;
        mm_inventory_ += fill.qty;
    }

    const double notional = static_cast<double>(fill.price) * fill.qty;
    const double fee      = is_maker ? cfg_.maker_rebate * notional
                                     : -cfg_.taker_fee   * notional;
    mm_cash_  += fee;
    fee_pnl_  += fee;

    const Price  mid = compute_mid();
    const double sp  = mm_sold
        ? static_cast<double>(fill.price - mid)
        : static_cast<double>(mid - fill.price);
    spread_pnl_ += sp * fill.qty;

    if (is_informed) {
        const double adv = mm_sold
            ? static_cast<double>(true_value_ - fill.price) * fill.qty
            : static_cast<double>(fill.price - true_value_) * fill.qty;
        adv_selection_ += adv;
    }

    ++fill_count_;
    qty_filled_ += fill.qty;

    const double pnl = current_pnl();
    if (pnl > peak_pnl_) peak_pnl_ = pnl;
    const double dd = peak_pnl_ - pnl;
    if (dd > max_drawdown_) max_drawdown_ = dd;

    pending_fills_.push_back(fill);

    if (std::abs(mm_inventory_) > cfg_.inventory_cap) hit_cap_ = true;
}

// ── Event processors ──────────────────────────────────────────────────────────

void SimBase::process_noise(Time t) {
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

void SimBase::process_informed(Time t) {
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

void SimBase::process_news(Time t, Price delta) {
    true_value_ = std::max(Price{1}, true_value_ + delta);
    push(EvNewsJump{news_.delta()}, news_.next_jump(t));
}

void SimBase::process_strategy_order(const Order& order) {
    if (cancelled_in_flight_.erase(order.id)) return;

    auto fills = book_.add(order);

    for (const auto& f : fills) {
        if (f.aggressive_id == order.id)
            on_mm_fill(f, /*is_maker=*/false);
    }

    Qty filled_as_aggressor = 0;
    for (const auto& f : fills) {
        if (f.aggressive_id == order.id) filled_as_aggressor += f.qty;
    }
    if (order.type == OrderType::Limit && filled_as_aggressor < order.qty) {
        mm_live_[order.id] = order.side;
    }
}

// ── make_result ───────────────────────────────────────────────────────────────

EpisodeResult SimBase::make_result() const {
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
