#include "metrics.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace mml {

StrategyStats evaluate(IStrategy& strategy, const EvalConfig& cfg) {
    std::vector<double> pnls, drawdowns, invs, spread_pnls;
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
    st.name           = strategy.name();
    st.mean_pnl       = mean(pnls);
    st.std_pnl        = stddev(pnls, st.mean_pnl);
    st.ci95_half      = 1.96 * st.std_pnl / std::sqrt(static_cast<double>(n));
    st.mean_drawdown  = mean(drawdowns);
    st.mean_abs_inv   = mean(invs);
    st.fill_rate      = total_fills / n;
    st.mean_spread_pnl = mean(spread_pnls);
    st.n_hit_cap      = n_hit_cap;
    return st;
}

void print_table(const std::vector<StrategyStats>& rows) {
    std::printf("\n%-20s  %10s  %10s  %10s  %10s  %10s  %8s  %8s\n",
                "Strategy", "PnL(mean)", "PnL(±95%)", "Drawdown",
                "|Inv|(mean)", "FillRate", "SprdPnL", "HitCap");
    std::puts(std::string(100, '-').c_str());
    for (const auto& r : rows) {
        std::printf("%-20s  %10.1f  %10.1f  %10.1f  %10.1f  %10.1f  %8.1f  %8d\n",
                    r.name.c_str(),
                    r.mean_pnl,
                    r.ci95_half,
                    r.mean_drawdown,
                    r.mean_abs_inv,
                    r.fill_rate,
                    r.mean_spread_pnl,
                    r.n_hit_cap);
    }
    std::puts("");
}

} // namespace mml
