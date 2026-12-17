"""View or headlessly test the arm.

  python replay.py data   --rep 5          # kinematic replay of one recorded good rep
  python replay.py ref                      # kinematic replay of the mean rep
  python replay.py sim                      # physics: PD servos track the reference from a random start
  python replay.py sim --headless           # no window; prints tracking error
  python replay.py sim --video out.mp4      # render a video (Colab); needs MUJOCO_GL=egl and `pip install mediapy`
  (macOS viewer: use `mjpython replay.py ...`)

Options: --seed N, --tempo 1.0, --kp-scale 1.0
"""
import argparse
import time

import mujoco
import numpy as np

from frames import direction_from_angles
from reference import Reference

SHOULDER = np.array([0.0, -0.25, 1.45])
ARM_LEN = 0.57


def setup():
    model = mujoco.MjModel.from_xml_path("arm.xml")
    data = mujoco.MjData(model)
    adr = {n: model.joint(n).qposadr[0] for n in ("shoulder_plane", "shoulder_abd")}
    return model, data, adr["shoulder_plane"], adr["shoulder_abd"]


def set_pose(model, data, qp, qa, plane_rad, abd_rad):
    data.qpos[qp], data.qpos[qa] = plane_rad, abd_rad
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)


def move_ghost(model, data, plane_rad, abd_rad):
    data.mocap_pos[0] = SHOULDER + ARM_LEN * direction_from_angles(plane_rad, abd_rad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["data", "ref", "sim"])
    ap.add_argument("--npz", default="data/processed/reps.npz")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tempo", type=float, default=1.0)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--video", default=None, help="render to this .mp4 instead of opening the viewer (use in Colab)")
    ap.add_argument("--duration", type=float, default=25.0)
    args = ap.parse_args()

    model, data, qp, qa = setup()
    ref = Reference.from_npz(args.npz, args.tempo)
    d = np.load(args.npz, allow_pickle=True)
    rng = np.random.default_rng(args.seed)
    dt_ctrl = 0.02                                   # 50 Hz control
    n_sub = int(round(dt_ctrl / model.opt.timestep))

    if args.mode == "data":
        good = np.where(d["label"] == "good")[0]
        i = good[args.rep % len(good)]
        a, b = d["offsets"][i], d["offsets"][i + 1]
        e, p = d["elev_t"][a:b], d["plane_t"][a:b]
        traj_t = np.arange(len(e)) / float(d["fs"])
    elif args.mode == "ref":
        traj_t, e, p, _ = ref.generate((ref.elev[0], ref.plane[0]), duration_s=ref.tau * 3, dt=dt_ctrl)
    else:
        y0 = (rng.uniform(0, 140), rng.uniform(-40, 40))
        print(f"random start: elevation {y0[0]:.0f} deg, plane {y0[1]:.0f} deg")
        traj_t, e, p, _ = ref.generate(y0, duration_s=args.duration, dt=dt_ctrl)

    pl, ab = np.radians(p), np.radians(e)            # right-arm model convention (dataset.py already mirrored left arms)
    set_pose(model, data, qp, qa, pl[0], ab[0])

    def step(k):
        move_ghost(model, data, pl[k], ab[k])
        if args.mode == "sim":
            data.ctrl[0], data.ctrl[1] = pl[k], ab[k]
            for _ in range(n_sub):
                mujoco.mj_step(model, data)
        else:
            set_pose(model, data, qp, qa, pl[k], ab[k])

    if args.headless or args.video:
        renderer = mujoco.Renderer(model, height=480, width=640) if args.video else None
        frames, err = [], []
        for k in range(len(traj_t)):
            step(k)
            err.append(np.degrees(data.qpos[qa]) - e[k])
            if renderer is not None:
                renderer.update_scene(data, camera="front")
                frames.append(renderer.render())
        err = np.array(err)
        print(f"abduction error (deg): rms {np.sqrt((err**2).mean()):.2f}, "
              f"max {np.abs(err).max():.1f}, steady-state mean {err[len(err)//2:].mean():.2f}")
        if frames:
            import mediapy
            mediapy.write_video(args.video, frames, fps=int(round(1 / dt_ctrl)))
            print(f"wrote {args.video} ({len(frames)} frames)")
        return

    import mujoco.viewer as mjv   # alias: a bare `import mujoco.viewer` here would make `mujoco` local to main()
    with mjv.launch_passive(model, data) as viewer:
        k = 0
        while viewer.is_running():
            t0 = time.time()
            step(k % len(traj_t))
            k += 1
            viewer.sync()
            time.sleep(max(0.0, dt_ctrl - (time.time() - t0)))


if __name__ == "__main__":
    main()
