"""Train PPO agent on MMLGymEnv using Stable-Baselines3.

5 independent training seeds × 5 000 episodes each, with 4 parallel
environments per seed (DummyVecEnv).  Best seed by val-PnL is kept.

Usage:
    python train_ppo.py          # train all 5 seeds × 5 000 eps
    python train_ppo.py --fast   # 500 episodes per seed (CI / smoke test)
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from mml_env import MMLGymEnv, make_sim_config

MODELS_DIR  = pathlib.Path(__file__).parent / "models"
RESULTS_DIR = pathlib.Path(__file__).parent.parent / "results"
MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

N_ENVS = 4

# Seeds 2000-2199 (disjoint from training 0-1999 and test 5000-5199)
VAL_SEED_BASE  = 2000
VAL_N_EPISODES = 100


def val_mean_pnl(model: PPO, n_episodes: int = VAL_N_EPISODES) -> float:
    cfg = make_sim_config()
    env = MMLGymEnv(cfg)
    pnls = []
    for i in range(n_episodes):
        obs, _ = env.reset(options={"seed_offset": VAL_SEED_BASE + i})
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, _, info = env.step(int(action))
        pnls.append(info.get("pnl_ticks", 0.0))
    return float(np.mean(pnls))


class EpisodeLogger(BaseCallback):
    """Logs mean episode PnL every LOG_FREQ episodes; records training curve."""
    LOG_FREQ = 200

    def __init__(self):
        super().__init__()
        self._ep_pnls: list[float] = []
        self._ep_count = 0
        self.curve: list[tuple[int, float]] = []  # (episode, mean_pnl_last_LOG_FREQ)

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "pnl_ticks" in info:
                self._ep_pnls.append(info["pnl_ticks"])
                self._ep_count += 1
                if self._ep_count % self.LOG_FREQ == 0:
                    mean = float(np.mean(self._ep_pnls[-self.LOG_FREQ:]))
                    self.curve.append((self._ep_count, mean))
                    print(f"    ep {self._ep_count:5d}  mean_pnl(last {self.LOG_FREQ}) = {mean:+8.0f}")
        return True


def _measure_steps_per_ep(cfg) -> int:
    """Measure average episode length via 10 warmup rollouts."""
    env = MMLGymEnv(cfg)
    steps = []
    for i in range(10):
        obs, _ = env.reset(options={"seed_offset": i})
        n, done = 0, False
        while not done:
            obs, _, done, _, _ = env.step(3)
            n += 1
        steps.append(n)
    return int(np.mean(steps)) + 1


def train_one_seed(train_seed: int, n_episodes: int) -> tuple[PPO, float]:
    """Train PPO with 4 parallel envs. Returns (model, val_pnl)."""
    print(f"\n── Training seed {train_seed} ({n_episodes} episodes, {N_ENVS} envs) ──")

    cfg = make_sim_config()
    cfg.seed = train_seed * 10_000  # distinct RNG stream per seed

    steps_per_ep = _measure_steps_per_ep(cfg)
    print(f"    Measured ~{steps_per_ep} steps/episode (10 warmup runs)")

    # Each parallel env gets a non-overlapping seed range so episodes don't correlate
    def make_env_fn(env_idx: int):
        def _init():
            ecfg = make_sim_config()
            ecfg.seed = cfg.seed + env_idx * 100_000
            return MMLGymEnv(ecfg)
        return _init

    vec_env = DummyVecEnv([make_env_fn(i) for i in range(N_ENVS)])

    # Total timesteps = episodes × steps_per_ep (all envs contribute equally)
    total_timesteps = steps_per_ep * n_episodes

    model = PPO(
        "MlpPolicy", vec_env,
        learning_rate    = 3e-4,
        n_steps          = 512,           # steps per env per update → 512×4=2048 total
        batch_size       = 256,
        n_epochs         = 10,
        gamma            = 0.99,
        gae_lambda       = 0.95,
        clip_range       = 0.2,
        ent_coef         = 0.01,
        policy_kwargs    = dict(net_arch=[256, 256]),
        verbose          = 0,
        seed             = train_seed,
    )

    t0 = time.time()
    cb = EpisodeLogger()
    model.learn(total_timesteps=total_timesteps, callback=cb, progress_bar=False)
    elapsed = time.time() - t0

    vpnl = val_mean_pnl(model)
    print(f"    done in {elapsed:.1f}s  |  val_mean_pnl = {vpnl:+.1f}")

    model_path = MODELS_DIR / f"ppo_seed{train_seed}"
    model.save(str(model_path))
    print(f"    saved → {model_path}.zip")
    return model, vpnl, cb.curve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true",
                        help="500 episodes/seed (smoke test)")
    args = parser.parse_args()

    n_episodes = 500 if args.fast else 5000

    train_seeds = [0, 1, 2, 3, 4]
    results: list[tuple[int, float]] = []
    all_curves: dict[str, dict] = {}

    for s in train_seeds:
        _, vpnl, curve = train_one_seed(s, n_episodes)
        results.append((s, vpnl))
        all_curves[str(s)] = {
            "episodes": [c[0] for c in curve],
            "mean_pnl": [c[1] for c in curve],
            "val_pnl":  vpnl,
        }

    print("\n─── Validation summary ───────────────────────────────────")
    for s, v in results:
        print(f"  seed {s}: val_mean_pnl = {v:+.1f}")

    best_seed, best_vpnl = max(results, key=lambda x: x[1])
    print(f"\nBest seed: {best_seed} (val_pnl={best_vpnl:+.1f})")

    best_src = MODELS_DIR / f"ppo_seed{best_seed}.zip"
    best_dst = MODELS_DIR / "ppo_best.zip"
    best_dst.write_bytes(best_src.read_bytes())
    print(f"Best model saved to {best_dst}")

    curves_path = RESULTS_DIR / "training_curves.json"
    curves_path.write_text(json.dumps(
        {"n_episodes": n_episodes, "best_seed": best_seed, "curves": all_curves},
        indent=2))
    print(f"Training curves saved to {curves_path}")


if __name__ == "__main__":
    main()
