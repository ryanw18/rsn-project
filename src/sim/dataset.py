"""Run the IMU pipeline over every bag in config/sessions.yaml and save the reps.

Usage:  python dataset.py [--config config/sessions.yaml] [--out data/processed] [--plot]

Outputs:
  reps.npz  phase_elev (R,N), phase_plane (R,N), elev_t / plane_t (concatenated) + offsets
  reps.csv  one row per rep: bag, subject, arm, label, plus the scalar features
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from frames import shoulder_angles
from kinematics import (calculate_elevation_angle, calculate_plane_drift,
                        find_initial_rest, get_rotations)
from reps import SegmentConfig, process_signals


def process_bag(entry, plane_refs, cfg):
    t, acc, gyr, _, quat = get_rotations(entry["path"], entry.get("mag_cal", "config/mag_cal.json"))

    # Sample-rate sanity check: the driver stamps messages on arrival, so look for gaps.
    dts = np.diff(t)
    print(f"  dt median {np.median(dts)*1e3:.1f} ms, max {dts.max()*1e3:.0f} ms, "
          f"{(dts > 2.5*np.median(dts)).sum()} gaps")

    rest = find_initial_rest(t, gyr, threshold=entry.get("rest_thr", 0.15))
    elev, v_arm, up = calculate_elevation_angle(t, acc, quat, rest)

    ref_name = entry.get("plane_ref", "self")
    ref_dir = None if ref_name == "self" else plane_refs[ref_name]
    plane, ref_dir = calculate_plane_drift(elev, v_arm, up, reference_plane_dir=ref_dir)
    plane_refs[entry["name"]] = ref_dir

    return process_signals(t, elev, plane, cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/sessions.yaml")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    conf = yaml.safe_load(open(args.config))
    cfg = SegmentConfig(fs=conf.get("fs", 50.0))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # bags that define their own plane first, so others can reference them
    bags = sorted(conf["bags"], key=lambda b: b.get("plane_ref", "self") != "self")
    plane_refs, rows, p_elev, p_plane, t_elev, t_plane, offs = {}, [], [], [], [], [], [0]

    for entry in bags:
        print(f"[{entry['name']}] {entry['label']}")
        res = process_bag(entry, plane_refs, cfg)
        print(f"  {len(res['reps'])} reps")
        for k, r in enumerate(res["reps"]):
            rows.append({"bag": entry["name"], "rep": k, "subject": entry.get("subject", ""),
                         "arm": entry.get("arm", "right"), "label": entry["label"],
                         **{kk: v for kk, v in r["features"].items()}})
            p_elev.append(r["phase_elev"]); p_plane.append(r["phase_plane"])
            t_elev.append(r["elev_t"]);     t_plane.append(r["plane_t"])
            offs.append(offs[-1] + len(r["elev_t"]))

    df = pd.DataFrame(rows)
    df.to_csv(out / "reps.csv", index=False)

    # store everything in the right-arm model convention (left arm mirrored)
    arms = df["arm"].to_numpy()
    sgn = np.where(arms == "left", -1.0, 1.0)
    p_plane = np.array(p_plane) * sgn[:, None]
    t_plane = np.concatenate([np.asarray(tp) * s for tp, s in zip(t_plane, sgn)])
    np.savez(out / "reps.npz",
             phase_elev=np.array(p_elev), phase_plane=p_plane,
             elev_t=np.concatenate(t_elev), plane_t=t_plane, offsets=np.array(offs),
             fs=cfg.fs, label=df["label"].to_numpy())
    print(f"Saved {len(df)} reps -> {out}")
    print(df.groupby("label")[["peak_deg", "duration_s", "plane_absmax_deg"]].describe().T)

    if args.plot:
        import matplotlib.pyplot as plt
        ph = np.linspace(0, 1, np.array(p_elev).shape[1])
        fig, ax = plt.subplots(2, 1, sharex=True, figsize=(9, 7))
        for lab, c in (("good", "tab:green"), ("bad", "tab:red")):
            m = (df["label"] == lab).to_numpy()
            for e, p in zip(np.array(p_elev)[m], p_plane[m]):
                ax[0].plot(ph, e, c=c, alpha=0.3); ax[1].plot(ph, p, c=c, alpha=0.3)
        ax[0].set_ylabel("elevation (deg)"); ax[1].set_ylabel("plane (deg)")
        ax[1].set_xlabel("phase (peak at 0.5)")
        plt.tight_layout(); plt.show()


if __name__ == "__main__":
    main()
