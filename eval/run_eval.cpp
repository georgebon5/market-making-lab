#include "metrics.hpp"
#include "json_writer.hpp"
#include "mml/strategies/fixed_spread.hpp"
#include "mml/strategies/inventory_skew.hpp"
#include "mml/strategies/avellaneda_stoikov.hpp"
#include "mml/strategies/as_with_signals.hpp"
#include "mml/strategies/asymmetric_skew.hpp"
#include "mml/strategies/momentum.hpp"
#include "mml/strategies/adaptive_spread.hpp"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

// ── Helpers ───────────────────────────────────────────────────────────────────

static mml::ASParams calibrate_as(mml::SimConfig sim_cfg, mml::ASParams init,
                                   int n_episodes = 50) {
    mml::SimConfig cal = sim_cfg;
    cal.seed = 0;
    mml::Simulator cal_sim(cal);
    return mml::ASParams::calibrate(cal_sim, init, n_episodes);
}

static std::vector<mml::StrategyStats> run_scenario(const char* label,
                         mml::SimConfig sim_cfg,
                         const mml::ASParams& as_params,
                         uint64_t base_seed,
                         int n_episodes) {
    mml::FixedSpreadStrategy     s1({5, 10});
    mml::InventorySkewStrategy   s2({5, 10, 0.2});
    mml::AvellanedaStoikovStrategy s3(as_params);

    mml::ASSignalParams sig;
    sig.gamma          = as_params.gamma;
    sig.sigma          = as_params.sigma;
    sig.kappa          = as_params.kappa;
    sig.qty            = as_params.qty;
    sig.imb_weight     = 2.0;
    sig.max_vol_factor = 3.0;
    mml::ASWithSignalsStrategy s4(sig);

    mml::AsymmetricSkewStrategy  s5({20, 1.0, 10, 200});
    mml::MomentumStrategy        s6({15, 5, 8.0, 0.2, 10});
    mml::AdaptiveSpreadStrategy  s7({5, 0.5, 2, 40, 10, 0.2});

    mml::EvalConfig eval;
    eval.n_episodes = n_episodes;
    eval.base_seed  = base_seed;
    eval.sim_cfg    = sim_cfg;

    std::vector<mml::StrategyStats> results;
    std::vector<mml::IStrategy*> strategies = {&s1, &s2, &s3, &s4, &s5, &s6, &s7};
    for (mml::IStrategy* s : strategies) {
        std::printf("  evaluating %-22s ...", s->name().c_str());
        std::fflush(stdout);
        results.push_back(mml::evaluate(*s, eval));
        std::puts(" done");
    }
    mml::print_table(results, label);
    return results;
}

// ── Ablation ──────────────────────────────────────────────────────────────────

static void run_ablation(mml::SimConfig sim_cfg, const mml::ASParams& as_params,
                          uint64_t base_seed, int n_episodes) {
    // base A-S (no signals)
    mml::AvellanedaStoikovStrategy s_base(as_params);

    // imbalance signal only: set max_vol_factor=1 to disable vol signal
    mml::ASSignalParams p_imb;
    p_imb.gamma = as_params.gamma; p_imb.sigma = as_params.sigma;
    p_imb.kappa = as_params.kappa; p_imb.qty   = as_params.qty;
    p_imb.imb_weight = 2.0; p_imb.max_vol_factor = 1.0;
    mml::ASWithSignalsStrategy s_imb(p_imb);

    // vol signal only: set imb_weight=0 to disable imbalance signal
    mml::ASSignalParams p_vol;
    p_vol.gamma = as_params.gamma; p_vol.sigma = as_params.sigma;
    p_vol.kappa = as_params.kappa; p_vol.qty   = as_params.qty;
    p_vol.imb_weight = 0.0; p_vol.max_vol_factor = 3.0;
    mml::ASWithSignalsStrategy s_vol(p_vol);

    // both signals
    mml::ASSignalParams p_both;
    p_both.gamma = as_params.gamma; p_both.sigma = as_params.sigma;
    p_both.kappa = as_params.kappa; p_both.qty   = as_params.qty;
    p_both.imb_weight = 2.0; p_both.max_vol_factor = 3.0;
    mml::ASWithSignalsStrategy s_both(p_both);

    mml::EvalConfig eval;
    eval.n_episodes = n_episodes;
    eval.base_seed  = base_seed;
    eval.sim_cfg    = sim_cfg;

    std::puts("\nAblation: AS signal components (200 test episodes each)");
    std::vector<mml::StrategyStats> results;
    std::vector<mml::IStrategy*> strategies = {&s_base, &s_imb, &s_vol, &s_both};
    for (mml::IStrategy* s : strategies) {
        std::printf("  evaluating %-22s ...", s->name().c_str());
        std::fflush(stdout);
        results.push_back(mml::evaluate(*s, eval));
        std::puts(" done");
    }
    // Rename for clarity
    results[0].name = "AS-base";
    results[1].name = "AS+imbalance";
    results[2].name = "AS+vol";
    results[3].name = "AS+both";
    mml::print_table(results, "Ablation: effect of each signal");
}

// ── main ─────────────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
    // Parse --json <file> option
    const char* json_path = nullptr;
    for (int i = 1; i < argc - 1; ++i) {
        if (std::strcmp(argv[i], "--json") == 0) {
            json_path = argv[i + 1];
        }
    }

    // Collect scenario results for optional JSON output
    std::vector<std::pair<std::string, std::vector<mml::StrategyStats>>> all_scenarios;
    // ── Base simulation config ────────────────────────────────────────────────
    mml::SimConfig base_cfg;
    base_cfg.duration     = 10'000;
    base_cfg.wakeup_every = 10;
    base_cfg.order_latency = 5;
    base_cfg.mid0         = 10'000;
    base_cfg.inventory_cap = 200;
    base_cfg.maker_rebate  = 1e-4;
    base_cfg.taker_fee     = 3e-4;
    base_cfg.flow.noise_rate    = 0.5;
    base_cfg.flow.informed_rate = 0.05;
    base_cfg.flow.news_rate     = 0.001;
    base_cfg.flow.noise_half_range = 10;
    base_cfg.flow.informed_edge_ticks = 2;
    base_cfg.flow.news_jump_size = 15;

    // ── Calibrate A-S sigma from training data (seeds 0..49) ─────────────────
    std::puts("Calibrating A-S sigma from 50 training episodes ...");
    mml::ASParams as_params;
    as_params.gamma = 0.1;
    as_params.kappa = 0.5;
    as_params.qty   = 10;
    as_params = calibrate_as(base_cfg, as_params, 50);
    std::printf("  Calibrated sigma = %.3f ticks\n\n", as_params.sigma);

    // ── Baseline evaluation (seeds 5000..5199) ────────────────────────────────
    std::puts("=== Baseline: 200 test episodes (seeds 5000-5199) ===");
    all_scenarios.emplace_back("Baseline (normal market)",
        run_scenario("Baseline (normal market)", base_cfg, as_params, 5000, 200));

    // ── Stress test 1: 2× volatility ─────────────────────────────────────────
    std::puts("=== Stress 1: 2x volatility ===");
    mml::SimConfig vol2_cfg = base_cfg;
    vol2_cfg.flow.news_jump_size   = 30;   // double news jumps
    vol2_cfg.flow.noise_half_range = 20;   // double noise range
    mml::ASParams as_vol2 = calibrate_as(vol2_cfg, as_params, 50);
    std::printf("  Recalibrated sigma = %.3f ticks\n\n", as_vol2.sigma);
    all_scenarios.emplace_back("2x Volatility",
        run_scenario("2x Volatility", vol2_cfg, as_vol2, 6000, 200));

    // ── Stress test 2: 3× informed trader rate ───────────────────────────────
    std::puts("=== Stress 2: 3x informed traders ===");
    mml::SimConfig inf3_cfg = base_cfg;
    inf3_cfg.flow.informed_rate = 0.15;    // 3× more informed flow
    mml::ASParams as_inf3 = calibrate_as(inf3_cfg, as_params, 50);
    std::printf("  Recalibrated sigma = %.3f ticks\n\n", as_inf3.sigma);
    all_scenarios.emplace_back("3x Informed Traders",
        run_scenario("3x Informed Traders", inf3_cfg, as_inf3, 7000, 200));

    // ── Stress test 3: 3× latency (wakeup also scaled so orders can rest) ───────
    // With latency > wakeup, every in-flight order is cancelled on the next wakeup.
    // Scale wakeup_every proportionally so the stress is on stale quotes, not zero fills.
    std::puts("=== Stress 3: 3x latency (latency=15, wakeup=30) ===");
    mml::SimConfig lat3_cfg = base_cfg;
    lat3_cfg.order_latency = 15;           // 3× latency
    lat3_cfg.wakeup_every  = 30;           // proportionally slower re-quoting
    all_scenarios.emplace_back("3x Latency",
        run_scenario("3x Latency", lat3_cfg, as_params, 8000, 200));

    // ── Ablation study ────────────────────────────────────────────────────────
    run_ablation(base_cfg, as_params, 9000, 200);

    // ── A-S gamma sweep: does higher risk-aversion help or hurt? ──────────────
    // Finding: larger γ magnifies the reservation-price skew term (−q·γ·σ²·(T-t)),
    // causing quotes to drift far from mid when inventory builds, worsening adv-sel.
    {
        std::puts("\nA-S gamma sweep (200 episodes, seeds 10000-10199)");
        mml::EvalConfig eval;
        eval.n_episodes = 200; eval.base_seed = 10000; eval.sim_cfg = base_cfg;
        const double gammas[] = {0.01, 0.05, 0.1, 0.3, 0.5};
        std::vector<mml::StrategyStats> gamma_results;
        for (double g : gammas) {
            mml::ASParams p = as_params;
            p.gamma = g;
            mml::AvellanedaStoikovStrategy s(p);
            s.set_name("AS(γ=" + std::to_string(g).substr(0,4) + ")");
            std::printf("  evaluating %-22s ...", s.name().c_str());
            std::fflush(stdout);
            gamma_results.push_back(mml::evaluate(s, eval));
            std::puts(" done");
        }
        mml::print_table(gamma_results, "A-S gamma sweep");
    }

    // ── InventorySkew spread sweep ────────────────────────────────────────────
    {
        std::puts("\nInventorySkew half-spread sweep (200 episodes, seeds 11000-11199)");
        mml::EvalConfig eval;
        eval.n_episodes = 200; eval.base_seed = 11000; eval.sim_cfg = base_cfg;
        const int spreads[] = {2, 3, 5, 8, 12, 20};
        std::vector<mml::StrategyStats> spread_results;
        for (int hs : spreads) {
            mml::InventorySkewStrategy s({static_cast<mml::Price>(hs), 10, 0.2});
            s.set_name("InvSkew(hs=" + std::to_string(hs) + ")");
            std::printf("  evaluating %-22s ...", s.name().c_str());
            std::fflush(stdout);
            spread_results.push_back(mml::evaluate(s, eval));
            std::puts(" done");
        }
        mml::print_table(spread_results, "InventorySkew half-spread sweep");
    }

    std::puts("NOTE: test seeds are disjoint from calibration seeds (0-49).");

    // ── Optional JSON output ───────────────────────────────────────────────────
    if (json_path) {
        const std::string json = mml::scenarios_to_json(all_scenarios, 200);
        std::ofstream f(json_path);
        if (f.is_open()) {
            f << json;
            std::printf("JSON results written to %s\n", json_path);
        } else {
            std::fprintf(stderr, "ERROR: cannot open %s for writing\n", json_path);
        }
    }

    return 0;
}
