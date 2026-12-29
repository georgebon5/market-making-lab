#include "mml/gym_env.hpp"
#include <algorithm>
#include <cmath>

namespace mml {

template<class... Ts> struct overloaded : Ts... { using Ts::operator()...; };
template<class... Ts> overloaded(Ts...) -> overloaded<Ts...>;

static constexpr Price HALF_SPREADS[] = {2, 3, 5, 8, 12, 20, 30};

MMLEnv::MMLEnv(SimConfig cfg) : SimBase(cfg) {}

// ── reset ─────────────────────────────────────────────────────────────────────

MMLEnv::Obs MMLEnv::reset(uint64_t seed_offset) {
    base_reset(cfg_.seed + seed_offset);
    live_ids_.clear();
    done_      = false;
    prev_pnl_  = 0.0;
    wakeup_time_ = 0;

    // Push initial events (same as Simulator::run)
    push(EvStrategyWakeup{},            0);
    push(EvNoiseArrival{},              noise_.next_arrival(0));
    push(EvInformedArrival{},           informed_.next_arrival(0));
    push(EvNewsJump{news_.delta()},     news_.next_jump(0));

    const bool has_wakeup = run_until_wakeup();
    if (!has_wakeup) done_ = true;
    return make_obs();
}

// ── step ──────────────────────────────────────────────────────────────────────

std::tuple<MMLEnv::Obs, float, bool, EpisodeResult>
MMLEnv::step(int action) {
    if (done_) return {make_obs(), 0.0f, true, make_result()};

    // Cancel all live quotes
    for (auto id : live_ids_) {
        if (!book_.cancel(id))
            cancelled_in_flight_.insert(id);
        mm_live_.erase(id);
    }
    live_ids_.clear();

    // Submit new quotes based on action
    if (action >= 1 && action <= 7) {
        const Price half = HALF_SPREADS[action - 1];
        const Price mid  = compute_mid();
        if (mid > 0) {
            auto submit = [&](Side side, Price price) {
                Order o{};
                o.id        = new_mm_id();
                o.side      = side;
                o.type      = OrderType::Limit;
                o.price     = price;
                o.qty       = QUOTE_QTY;
                o.remaining = QUOTE_QTY;
                o.time      = wakeup_time_ + cfg_.order_latency;
                o.trader_id = 2;
                live_ids_.push_back(o.id);
                push(EvStrategyOrder{o}, wakeup_time_ + cfg_.order_latency);
            };
            submit(Side::Buy,  std::max(Price{1}, mid - half));
            submit(Side::Sell, mid + half);
        }
    }

    // Clear fills consumed this wakeup
    pending_fills_.clear();

    // Schedule next wakeup
    push(EvStrategyWakeup{}, wakeup_time_ + cfg_.wakeup_every);

    // Advance until next wakeup or end
    const bool has_wakeup = run_until_wakeup();

    const double cur_pnl = current_pnl();
    const float  reward  = static_cast<float>((cur_pnl - prev_pnl_) / 1000.0
                             - 0.001 * std::abs(static_cast<double>(mm_inventory_)
                                                / cfg_.inventory_cap));
    prev_pnl_ = cur_pnl;

    if (!has_wakeup || hit_cap_) done_ = true;

    return {make_obs(), reward, done_, make_result()};
}

// ── run_until_wakeup ──────────────────────────────────────────────────────────

bool MMLEnv::run_until_wakeup() {
    while (!pq_.empty()) {
        Event ev = pq_.top(); pq_.pop();
        if (ev.time > cfg_.duration) return false;

        if (std::holds_alternative<EvStrategyWakeup>(ev.payload)) {
            wakeup_time_ = ev.time;
            update_mid(compute_mid());
            // Capture state for make_obs()
            obs_best_bid_  = book_.best_bid().value_or(0);
            obs_best_ask_  = book_.best_ask().value_or(0);
            {
                const auto& bids = book_.bid_levels(1);
                const auto& asks = book_.ask_levels(1);
                obs_bid_L1_ = bids.empty() ? 0.0 : static_cast<double>(bids[0].second);
                obs_ask_L1_ = asks.empty() ? 0.0 : static_cast<double>(asks[0].second);
                const double total = obs_bid_L1_ + obs_ask_L1_;
                obs_imbalance_ = total > 0 ? (obs_bid_L1_ - obs_ask_L1_) / total : 0.0;
            }
            {
                double buy_fills = 0, sell_fills = 0;
                for (const auto& f : pending_fills_) {
                    if (f.aggressor_side == Side::Buy) sell_fills += f.qty;
                    else                               buy_fills  += f.qty;
                }
                const double total_f = buy_fills + sell_fills;
                obs_fill_sign_ = total_f > 0 ? (buy_fills - sell_fills) / total_f : 0.0;
            }
            return true;
        }

        std::visit(overloaded{
            [&](EvNoiseArrival)      { process_noise(ev.time); },
            [&](EvInformedArrival)   { process_informed(ev.time); },
            [&](EvNewsJump& j)       { process_news(ev.time, j.delta); },
            [&](EvStrategyOrder& so) { process_strategy_order(so.order); },
            [&](EvStrategyWakeup)    { /* handled above */ },
        }, ev.payload);

        if (hit_cap_) return false;
    }
    return false;
}

// ── make_obs ──────────────────────────────────────────────────────────────────

MMLEnv::Obs MMLEnv::make_obs() const {
    const double mid     = static_cast<double>(last_mid_ > 0 ? last_mid_ : cfg_.mid0);
    const double spread  = obs_best_ask_ > obs_best_bid_ && obs_best_bid_ > 0
                           ? static_cast<double>(obs_best_ask_ - obs_best_bid_) : 0.0;

    Obs o{};
    o[0] = static_cast<float>(static_cast<double>(wakeup_time_) / cfg_.duration);
    o[1] = static_cast<float>(static_cast<double>(mm_inventory_) / cfg_.inventory_cap);
    o[2] = static_cast<float>(std::min(rolling_vol_ / 10.0, 1.0));
    o[3] = static_cast<float>(obs_imbalance_);
    o[4] = static_cast<float>(std::min(spread / 20.0, 1.0));
    o[5] = static_cast<float>(std::min(obs_bid_L1_ / 100.0, 1.0));
    o[6] = static_cast<float>(std::min(obs_ask_L1_ / 100.0, 1.0));
    o[7] = static_cast<float>(std::tanh(current_pnl() / 10000.0));
    o[8] = static_cast<float>((mid - static_cast<double>(cfg_.mid0))
                               / static_cast<double>(cfg_.mid0));
    o[9] = static_cast<float>(obs_fill_sign_);
    return o;
}

} // namespace mml
