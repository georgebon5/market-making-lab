"""Train PPO agent on MMLGymEnv using Stable-Baselines3.

5 independent training seeds × 1 000 episodes each.
Best seed (by mean PnL on validation episodes) is kept for final eval.

Usage:
    python train_ppo.py          # train all 5 seeds
    python train_ppo.py --fast   # 200 episodes per seed (CI / smoke test)
"""
import argparse
import pathlib
import sys
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from mml_env import MMLGymEnv, make_sim_config

MODELS_DIR = pathlib.Path(__file__).parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

# ── Validation episodes ───────────────────────────────────────────────────────
# Seeds 2000-2199 (disjoint from training seeds 0-1999 and test seeds 5000-5199)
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
    """Logs mean episode PnL every LOG_FREQ episodes to stdout."""
    LOG_FREQ = 50

    def __init__(self):
        super().__init__()
        self._ep_pnls: list[float] = []
        self._ep_count = 0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "pnl_ticks" in info:
                self._ep_pnls.append(info["pnl_ticks"])
                self._ep_count += 1
                if self._ep_count % self.LOG_FREQ == 0:
                    mean = np.mean(self._ep_pnls[-self.LOG_FREQ:])
                    print(f"    ep {self._ep_count:5d}  mean_pnl(last {self.LOG_FREQ}) = {mean:+8.0f}")
        return True


def train_one_seed(train_seed: int, n_episodes: int) -> tuple[PPO, float]:
    """Train PPO with a fixed training seed. Returns (model, val_pnl)."""
    print(f"\n── Training seed {train_seed} ({n_episodes} episodes) ──────────────")

    cfg = make_sim_config()
    cfg.seed = train_seed * 1000  # distinct RNG stream per seed

    def make_env():
        return MMLGymEnv(make_sim_config())

    # 1 environment (non-vectorised to keep things simple and reproducible)
    env = MMLGymEnv(cfg)

    # Measure actual average steps per episode (most episodes end via inventory cap
    # well before duration).  Use 5 warmup episodes to estimate, then cap at the
    # theoretical max (duration / wakeup_every) so very long episodes are accounted for.
    warmup_env = MMLGymEnv(cfg)
    _steps = []
    for _i in range(5):
        _obs, _ = warmup_env.reset(options={"seed_offset": _i})
        _n, _done = 0, False
        while not _done:
            _obs, _, _done, _, _ = warmup_env.step(3)
            _n += 1
        _steps.append(_n)
    steps_per_ep = int(np.mean(_steps)) + 1
    print(f"    Measured ~{steps_per_ep} steps/episode (from 5 warmup runs)")
    total_timesteps = steps_per_ep * n_episodes

    model = PPO(
        "MlpPolicy", env,
        learning_rate    = 3e-4,
        n_steps          = 1024,          # collect 1024 steps before update
        batch_size       = 64,
        n_epochs         = 10,
        gamma            = 0.99,
        gae_lambda       = 0.95,
        clip_range       = 0.2,
        ent_coef         = 0.01,          # encourage exploration
        verbose          = 0,
        seed             = train_seed,
    )

    t0 = time.time()
    model.learn(total_timesteps=total_timesteps,
                callback=EpisodeLogger(),
                progress_bar=False)
    elapsed = time.time() - t0

    vpnl = val_mean_pnl(model)
    print(f"    done in {elapsed:.1f}s  |  val_mean_pnl = {vpnl:+.1f}")

    model_path = MODELS_DIR / f"ppo_seed{train_seed}"
    model.save(str(model_path))
    print(f"    saved → {model_path}.zip")
    return model, vpnl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true",
                        help="200 episodes/seed (smoke test)")
    args = parser.parse_args()

    n_episodes = 200 if args.fast else 1000

    train_seeds = [0, 1, 2, 3, 4]
    results: list[tuple[int, float]] = []

    for s in train_seeds:
        _, vpnl = train_one_seed(s, n_episodes)
        results.append((s, vpnl))

    print("\n─── Validation summary ───────────────────────────────────")
    for s, v in results:
        print(f"  seed {s}: val_mean_pnl = {v:+.1f}")

    best_seed, best_vpnl = max(results, key=lambda x: x[1])
    print(f"\nBest seed: {best_seed} (val_pnl={best_vpnl:+.1f})")

    # Copy best model to ppo_best.zip
    best_src = MODELS_DIR / f"ppo_seed{best_seed}.zip"
    best_dst = MODELS_DIR / "ppo_best.zip"
    best_dst.write_bytes(best_src.read_bytes())
    print(f"Best model saved to {best_dst}")


if __name__ == "__main__":
    main()
