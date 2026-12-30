"""Gymnasium wrapper around the C++ mml_core.MMLEnv.

Provides make_sim_config() with the canonical calibrated parameters
(duration=10 000 ticks, informed edge=2 ticks, inventory cap=200)
and MMLGymEnv — a gymnasium.Env that delegates all simulation logic
to the compiled C++ extension.
"""
from __future__ import annotations
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mml_core


def make_sim_config() -> mml_core.SimConfig:
    cfg = mml_core.SimConfig()
    cfg.duration      = 10_000
    cfg.wakeup_every  = 10
    cfg.order_latency = 5
    cfg.mid0          = 10_000
    cfg.inventory_cap = 200
    cfg.maker_rebate  = 1e-4
    cfg.taker_fee     = 3e-4
    cfg.flow.noise_rate           = 0.5
    cfg.flow.informed_rate        = 0.05
    cfg.flow.news_rate            = 0.001
    cfg.flow.noise_half_range     = 10
    cfg.flow.informed_edge_ticks  = 2
    cfg.flow.news_jump_size       = 15
    return cfg


class MMLGymEnv(gym.Env):
    """Single-agent market-making Gymnasium environment.

    Uses the C++ MMLEnv for fast simulation. Each call to reset() starts
    a fresh independent episode by incrementing seed_offset. The caller
    can also pass a fixed seed_offset to reproduce a specific episode.
    """
    metadata = {"render_modes": []}

    def __init__(self, cfg: mml_core.SimConfig | None = None):
        super().__init__()
        self._cfg   = cfg or make_sim_config()
        self._env   = mml_core.MMLEnv(self._cfg)
        self._episode = 0

        obs_dim    = self._env.obs_dim
        action_dim = self._env.action_dim

        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(action_dim)

        self._last_info: mml_core.EpisodeResult | None = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        seed_offset = options.get("seed_offset", self._episode) if options else self._episode
        obs = self._env.reset(seed_offset)
        self._episode += 1
        return obs, {}

    def step(self, action: int):
        obs, reward, done, result = self._env.step(int(action))
        self._last_info = result
        info = {}
        if done:
            info["pnl_ticks"]           = result.pnl_ticks
            info["fill_count"]          = result.fill_count
            info["final_inventory"]     = result.final_inventory
            info["max_drawdown"]        = result.max_drawdown
            info["spread_pnl_ticks"]    = result.spread_pnl_ticks
            info["adv_selection_ticks"] = result.adv_selection_ticks
            info["fee_pnl_ticks"]       = result.fee_pnl_ticks
            info["hit_cap"]             = result.hit_cap
        return obs, float(reward), done, False, info  # truncated=False

    def render(self):
        pass
