#include "metrics.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace mml {

StrategyStats evaluate(IStrategy& strategy, const EvalConfig& cfg) {
    std::vector<double> pnls, drawdowns, invs, spread_pnls, adv_sels, fee_pnls;
    pnls.reserve(cfg.n_episodes);

    int n_hit_cap = 0;
    double total_fills = 0.0;

    for (int i = 0; i < cfg.n_episodes; ++i) {
        SimConfig sc  = cfg.sim_cfg;
        sc.seed       = cfg.base_seed + static_cast<uint64_t>(i);
        Simulator sim(sc);
        auto r = sim.run(strategy);

        pnls.push_back(r.pnl_ticks);
        drawdowns.push_back(r.max_drawdown);
        invs.push_back(static_cast<double>(std::abs(r.final_inventory)));
        spread_pnls.push_back(r.spread_pnl_ticks);
        adv_sels.push_back(r.adv_selection_ticks);
        fee_pnls.push_back(r.fee_pnl_ticks);
        total_fills += r.fill_count;
        if (r.hit_cap) ++n_hit_cap;
    }

    const int n = cfg.n_episodes;
    auto mean = [&](const std::vector<double>& v) {
        return std::accumulate(v.begin(), v.end(), 0.0) / n;
    };
    auto stddev = [&](const std::vector<double>& v, double m) {
        double s = 0.0;
        for (double x : v) s += (x - m) * (x - m);
        return std::sqrt(s / std::max(1, n - 1));
    };

    StrategyStats st;
    st.name               = strategy.name();
    st.mean_pnl           = mean(pnls);
    st.std_pnl            = stddev(pnls, st.mean_pnl);
    st.ci95_half          = 1.96 * st.std_pnl / std::sqrt(static_cast<double>(n));
    st.mean_spread_pnl    = mean(spread_pnls);
    st.mean_adv_selection = mean(adv_sels);
    st.mean_fee_pnl       = mean(fee_pnls);
    st.mean_drawdown      = mean(drawdowns);
    st.mean_abs_inv       = mean(invs);
    st.fill_rate          = total_fills / n;
    st.n_hit_cap          = n_hit_cap;
    return st;
}

void print_table(const std::vector<StrategyStats>& rows, const char* title) {
    if (title) std::printf("\n=== %s ===\n", title);
    std::printf("\n%-22s  %9s  %9s  %9s  %9s  %9s  %9s  %8s  %8s\n",
                "Strategy", "PnL(mean)", "±95%CI",
                "SprdPnL", "AdvSel", "FeePnL",
                "Drawdown", "FillRate", "HitCap");
    std::puts(std::string(104, '-').c_str());
    for (const auto& r : rows) {
        std::printf("%-22s  %9.1f  %9.1f  %9.1f  %9.1f  %9.1f  %9.1f  %8.1f  %8d\n",
                    r.name.c_str(),
                    r.mean_pnl,
                    r.ci95_half,
                    r.mean_spread_pnl,
                    r.mean_adv_selection,
                    r.mean_fee_pnl,
                    r.mean_drawdown,
                    r.fill_rate,
                    r.n_hit_cap);
    }
    std::puts("");
}

} // namespace mml
