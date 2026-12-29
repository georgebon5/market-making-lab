#include "metrics.hpp"
#include "mml/strategies/fixed_spread.hpp"
#include "mml/strategies/inventory_skew.hpp"
#include "mml/strategies/avellaneda_stoikov.hpp"
#include "mml/strategies/as_with_signals.hpp"
#include <cstdio>
#include <vector>

int main() {
    // ── Base simulation config ────────────────────────────────────────────────
    mml::SimConfig sim_cfg;
    sim_cfg.duration     = 10'000;
    sim_cfg.wakeup_every = 10;
    sim_cfg.order_latency = 5;
    sim_cfg.mid0         = 10'000;
    sim_cfg.inventory_cap = 200;
    sim_cfg.maker_rebate  = 1e-4;
    sim_cfg.taker_fee     = 3e-4;
    sim_cfg.flow.noise_rate    = 0.5;
    sim_cfg.flow.informed_rate = 0.05;
    sim_cfg.flow.news_rate     = 0.001;
    sim_cfg.flow.noise_half_range = 10;
    sim_cfg.flow.informed_edge_ticks = 2;
    sim_cfg.flow.news_jump_size = 15;

    // ── Calibrate A-S sigma from training data (seeds 0..49) ─────────────────
    std::puts("Calibrating A-S sigma from 50 training episodes ...");
    mml::SimConfig cal_cfg = sim_cfg;
    cal_cfg.seed = 0;
    mml::Simulator cal_sim(cal_cfg);

    mml::ASParams as_params;
    as_params.gamma = 0.1;
    as_params.kappa = 0.5;
    as_params.qty   = 10;
    as_params = mml::ASParams::calibrate(cal_sim, as_params, 50);
    std::printf("  Calibrated sigma = %.3f ticks\n\n", as_params.sigma);

    // ── Strategies ────────────────────────────────────────────────────────────
    mml::FixedSpreadStrategy     s1({5, 10});
    mml::InventorySkewStrategy   s2({5, 10, 0.2});
    mml::AvellanedaStoikovStrategy s3(as_params);

    mml::ASSignalParams sig_params;
    sig_params.gamma         = as_params.gamma;
    sig_params.sigma         = as_params.sigma;
    sig_params.kappa         = as_params.kappa;
    sig_params.qty           = as_params.qty;
    sig_params.imb_weight    = 2.0;
    sig_params.max_vol_factor = 3.0;
    mml::ASWithSignalsStrategy s4(sig_params);

    // ── Evaluation (seeds 5000..5199, disjoint from training) ────────────────
    mml::EvalConfig eval;
    eval.n_episodes = 200;
    eval.base_seed  = 5000;
    eval.sim_cfg    = sim_cfg;

    std::puts("Running 200 test episodes per strategy ...");
    std::vector<mml::StrategyStats> results;
    for (mml::IStrategy* s : {(mml::IStrategy*)&s1, &s2, &s3, &s4}) {
        std::printf("  evaluating %-20s ...", s->name().c_str());
        std::fflush(stdout);
        results.push_back(mml::evaluate(*s, eval));
        std::puts(" done");
    }

    mml::print_table(results);

    std::puts("NOTE: test seeds are disjoint from calibration seeds.");
    std::puts("      RL baseline not yet implemented (Phase 5).");
    return 0;
}
