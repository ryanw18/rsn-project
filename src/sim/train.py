"""Train a PPO policy on LateralRaiseEnv.

  python train.py --steps 1000000 --envs 4
Outputs: models/ppo_lateral.zip, models/vecnorm.pkl (needed at evaluation time), checkpoints in models/ckpt/.
"""
import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from env import LateralRaiseEnv


def make_env(rank, seed, npz, **kw):
    def _f():
        e = Monitor(LateralRaiseEnv(npz=npz, **kw))
        e.reset(seed=seed + rank)
        return e
    return _f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data/processed/reps.npz")
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models")
    ap.add_argument("--speed-limit", type=float, default=None, help="deg/s above which joint speed is penalised (e.g. 120)")
    ap.add_argument("--speed-penalty", type=float, default=0.0, help="weight of that penalty (e.g. 0.5)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    kw = dict(speed_limit_deg_s=args.speed_limit, speed_penalty=args.speed_penalty)
    fns = [make_env(i, args.seed, args.npz, **kw) for i in range(args.envs)]
    venv = SubprocVecEnv(fns) if args.envs > 1 else DummyVecEnv(fns)
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.98)

    model = PPO("MlpPolicy", venv, n_steps=512, batch_size=1024, n_epochs=10,
                gamma=0.98, gae_lambda=0.95, learning_rate=3e-4, clip_range=0.2,
                policy_kwargs=dict(net_arch=[128, 128]), seed=args.seed, device="cpu", verbose=1)
    ckpt = CheckpointCallback(save_freq=max(1, 200_000 // args.envs), save_path=f"{args.out}/ckpt",
                              name_prefix="ppo", save_vecnormalize=True)
    model.learn(total_timesteps=args.steps, callback=ckpt)
    model.save(f"{args.out}/ppo_lateral")
    venv.save(f"{args.out}/vecnorm.pkl")
    print("saved", f"{args.out}/ppo_lateral.zip", f"{args.out}/vecnorm.pkl")


if __name__ == "__main__":
    main()
