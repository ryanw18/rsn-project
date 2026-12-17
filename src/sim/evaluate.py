"""Compare the learned policy with the hand-tuned PD baseline from the same random starts.

  python evaluate.py --policy models/ppo_lateral.zip --starts 30 [--randomized] [--plot out.png] [--video out.mp4]

Baseline = PD servos following Reference.generate() (what replay.py `sim` does).
Both are scored against the same quantity: the mean rep at the env's current phase.
Metrics use the elevation error: rms after a 3 s settling window, max after it, and time to first get within 10 deg.
"""
import argparse

import numpy as np

from env import DELTA_MAX, DT, LateralRaiseEnv


def make_starts(n, seed=123):
    rng = np.random.default_rng(seed)
    return [{"q0": (float(rng.uniform(0, 150)), float(rng.uniform(-40, 40))),
             "qd0": (float(rng.uniform(-30, 30)), 0.0)} for _ in range(n)]


def rollout(env, act_fn, start, frames=None):
    obs, _ = env.reset(options=start)
    rec = {k: [] for k in ("elev", "ref_elev", "plane", "ref_plane", "elev_err", "plane_err", "reward", "speed")}
    done, k = False, 0
    while not done:
        obs, r, term, trunc, info = env.step(act_fn(obs, k))
        rec["elev"].append(info["elev_deg"]); rec["ref_elev"].append(info["ref_elev_deg"])
        rec["plane"].append(info["plane_deg"]); rec["ref_plane"].append(info["ref_plane_deg"])
        rec["elev_err"].append(info["elev_err_deg"]); rec["plane_err"].append(info["plane_err_deg"])
        rec["reward"].append(r); rec["speed"].append(max(abs(info["elev_vel_deg_s"]), abs(info["plane_vel_deg_s"])))
        if frames is not None:
            frames.append(env.render())
        done, k = term or trunc, k + 1
    return {k_: np.array(v) for k_, v in rec.items()}


def save_traj(rec, path):
    """Joint trajectory (radians) for render_traj.py. No rendering happens in this process."""
    np.savez(path, q_plane=np.radians(rec["plane"]), q_abd=np.radians(rec["elev"]),
             ref_plane=np.radians(rec["ref_plane"]), ref_abd=np.radians(rec["ref_elev"]))


def baseline_fn(env, start):
    """PD servos tracking the any-start generator, expressed as env actions."""
    e0, p0 = start["q0"]
    ve, vp = start.get("qd0", (0.0, 0.0))
    _, tgt_e, tgt_p, _ = env.ref.generate((e0, p0), (ve, vp), duration_s=env.max_steps * DT + 1.0, dt=DT,
                                          tempo=start.get("tempo", 1.0))
    def act(obs, k):
        target = np.array([np.radians(tgt_p[k + 1]), np.radians(tgt_e[k + 1])])
        return np.clip((target - env.q()) / DELTA_MAX, -1.0, 1.0)
    return act


def metrics(rec, settle_s=3.0):
    e, pe = rec["elev_err"], rec["plane_err"]; k = int(settle_s / DT)
    bad = np.where(np.abs(e) >= 10.0)[0]            # last sample outside +-10 deg of the rep
    return {"rms_deg": float(np.sqrt(np.mean(e[k:] ** 2))), "max_deg": float(np.abs(e[k:]).max()),
            "plane_rms_deg": float(np.sqrt(np.mean(pe[k:] ** 2))),
            "start_err_deg": float(abs(e[0])),
            "settle_s": float((bad[-1] + 1) * DT) if bad.size else 0.0,
            "peak_speed": float(rec["speed"].max()), "reward": float(rec["reward"].mean())}


def summarize(name, ms):
    a = {k: np.array([m[k] for m in ms]) for k in ms[0]}
    far = a["start_err_deg"] > 10.0                  # starts that actually begin off the rep
    st = f"{np.median(a['settle_s'][far]):.2f} s" if far.any() else "n/a"
    print(f"{name:7s} rms {a['rms_deg'].mean():5.1f} deg (plane {a['plane_rms_deg'].mean():4.1f}) | worst max {a['max_deg'].max():5.1f} | "
          f"settle time (starts >10 deg off, n={int(far.sum())}): median {st} | "
          f"peak joint speed: median {np.median(a['peak_speed']):5.0f}, max {a['peak_speed'].max():5.0f} deg/s | reward {a['reward'].mean():.3f}")


def load_policy(path, vecnorm_path):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    model = PPO.load(path, device="cpu")
    vn = VecNormalize.load(vecnorm_path, DummyVecEnv([lambda: LateralRaiseEnv()]))
    vn.training = False
    def act(obs, k):
        o = vn.normalize_obs(obs[None, :])
        return model.predict(o, deterministic=True)[0][0]
    return act


def main():
    import sys
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data/processed/reps.npz")
    ap.add_argument("--policy", default="models/ppo_lateral.zip")
    ap.add_argument("--vecnorm", default="models/vecnorm.pkl")
    ap.add_argument("--starts", type=int, default=30)
    ap.add_argument("--randomized", action="store_true", help="also randomise mass and tempo (default: nominal)")
    ap.add_argument("--plot", default=None)
    ap.add_argument("--video", default=None)
    args = ap.parse_args()

    env = LateralRaiseEnv(npz=args.npz, randomize=False)
    pol = load_policy(args.policy, args.vecnorm)
    starts = make_starts(args.starts)
    if args.randomized:
        rng = np.random.default_rng(7)
        for s in starts:
            s["tempo"], s["mass_scale"] = float(rng.uniform(0.8, 1.25)), float(rng.uniform(0.8, 1.25))

    base, learned = [], []
    for s in starts:
        base.append(rollout(env, baseline_fn(env, s), s))
        learned.append(rollout(env, pol, s))
    print(f"{len(starts)} random starts, {'randomised mass/tempo' if args.randomized else 'nominal mass/tempo'}")
    summarize("PD", [metrics(r) for r in base])
    summarize("policy", [metrics(r) for r in learned])

    if args.plot:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
        t = np.arange(len(base[0]["elev"])) * DT
        for ax, i in zip(axes.ravel(), range(4)):
            ax.plot(t, learned[i]["ref_elev"], "k--", label="reference")
            ax.plot(t, base[i]["elev"], label="PD baseline"); ax.plot(t, learned[i]["elev"], label="policy")
            ax.set_title(f"start {starts[i]['q0'][0]:.0f} deg"); ax.set_ylabel("elevation (deg)")
        axes[1, 0].set_xlabel("time (s)"); axes[0, 0].legend()
        plt.tight_layout(); plt.savefig(args.plot, dpi=120); print("wrote", args.plot)

    if args.video:
        import subprocess, sys
        save_traj(learned[0], "traj.npz")
        print(f"rendering {args.video} in a separate process ...", flush=True)
        rc = subprocess.run([sys.executable, "render_traj.py", "traj.npz", args.video]).returncode
        print("video render exit code:", rc, "(0 = ok)", flush=True)


if __name__ == "__main__":
    main()
