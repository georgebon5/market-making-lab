#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include "mml/gym_env.hpp"

namespace py = pybind11;
using namespace mml;

PYBIND11_MODULE(mml_core, m) {
    m.doc() = "Market-making lab C++ core (gym interface)";

    // ── SimConfig ─────────────────────────────────────────────────────────────
    py::class_<FlowConfig>(m, "FlowConfig")
        .def(py::init<>())
        .def_readwrite("noise_rate",          &FlowConfig::noise_rate)
        .def_readwrite("informed_rate",       &FlowConfig::informed_rate)
        .def_readwrite("news_rate",           &FlowConfig::news_rate)
        .def_readwrite("noise_half_range",    &FlowConfig::noise_half_range)
        .def_readwrite("informed_edge_ticks", &FlowConfig::informed_edge_ticks)
        .def_readwrite("news_jump_size",      &FlowConfig::news_jump_size);

    py::class_<SimConfig>(m, "SimConfig")
        .def(py::init<>())
        .def_readwrite("seed",          &SimConfig::seed)
        .def_readwrite("duration",      &SimConfig::duration)
        .def_readwrite("wakeup_every",  &SimConfig::wakeup_every)
        .def_readwrite("order_latency", &SimConfig::order_latency)
        .def_readwrite("depth_levels",  &SimConfig::depth_levels)
        .def_readwrite("mid0",          &SimConfig::mid0)
        .def_readwrite("inventory_cap", &SimConfig::inventory_cap)
        .def_readwrite("maker_rebate",  &SimConfig::maker_rebate)
        .def_readwrite("taker_fee",     &SimConfig::taker_fee)
        .def_readwrite("flow",          &SimConfig::flow);

    // ── EpisodeResult ─────────────────────────────────────────────────────────
    py::class_<EpisodeResult>(m, "EpisodeResult")
        .def_readonly("pnl_ticks",           &EpisodeResult::pnl_ticks)
        .def_readonly("cash_ticks",          &EpisodeResult::cash_ticks)
        .def_readonly("final_inventory",     &EpisodeResult::final_inventory)
        .def_readonly("fill_count",          &EpisodeResult::fill_count)
        .def_readonly("max_drawdown",        &EpisodeResult::max_drawdown)
        .def_readonly("spread_pnl_ticks",    &EpisodeResult::spread_pnl_ticks)
        .def_readonly("adv_selection_ticks", &EpisodeResult::adv_selection_ticks)
        .def_readonly("fee_pnl_ticks",       &EpisodeResult::fee_pnl_ticks)
        .def_readonly("hit_cap",             &EpisodeResult::hit_cap);

    // ── MMLEnv ────────────────────────────────────────────────────────────────
    py::class_<MMLEnv>(m, "MMLEnv")
        .def(py::init<SimConfig>(), py::arg("cfg"))
        .def_property_readonly("obs_dim",    &MMLEnv::obs_dim)
        .def_property_readonly("action_dim", &MMLEnv::action_dim)
        .def("reset", [](MMLEnv& env, uint64_t seed_offset) {
            auto arr = env.reset(seed_offset);
            return py::array_t<float>(MMLEnv::OBS_DIM, arr.data());
        }, py::arg("seed_offset") = 0,
           "Start a new episode. Returns observation numpy array (float32).")
        .def("step", [](MMLEnv& env, int action) {
            auto [obs, reward, done, result] = env.step(action);
            auto np_obs = py::array_t<float>(MMLEnv::OBS_DIM, obs.data());
            return py::make_tuple(np_obs, reward, done, result);
        }, py::arg("action"),
           "Apply action, advance to next wakeup. Returns (obs, reward, done, info).");
}
