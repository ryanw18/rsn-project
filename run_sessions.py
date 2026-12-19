"""Run every recorded IMU session against one reference video, for the report.

    python run_sessions.py                      # defaults below
    python run_sessions.py --data ../FP-github/rsn-project/src/data --out report

For each session folder (a rosbag2 .mcap) this
  1. converts the bag to CSV (Vids/<session>.csv, skipped if it already exists),
  2. compares it rep by rep with the simulated IMU from the reference pose
     (same template for every session), and writes reps.json / reps.csv /
     score.json / plots to <out>/runs/<session>/,
then
  3. estimates sensor bias and noise from each session's quietest 2 s (rest),
  4. reruns the comparison with a few analysis settings changed (sensitivity),
  5. writes <out>/summary.csv, <out>/rest_noise.csv and <out>/sensitivity.csv.

The imu_calibration bag is not used: the sensor moves throughout it, so it
gives no noise figures.

report_figures.py turns these into the report figures.
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from imu_sim.imu_io import load_imu_csv
from imu_sim.pose import PoseSequence
from imu_sim.reps import RepConfig, compare_reps, reps_table
from imu_sim.score import save_score, score_reps
from imu_sim.virtual_imu import SimConfig, simulate_imu
from mcap_to_csv import read_imu_bag

HERE = Path(__file__).resolve().parent

# Session folder -> label used in tables and figures. Order = figure order.
SESSIONS = {
    "good_form_1": "Good form 1",
    "good_form_2": "Good form 2",
    "too_high": "Too high",
    "too_low": "Too low",
    "fast_choppy": "Fast / choppy",
    "rotated_or_wrong_plane": "Wrong plane",
}

# One analysis setting changed at a time; the default is included in each sweep.
SWEEPS = {
    "compare_cutoff_hz": ("cutoff", [1.0, 1.5, 2.0, 3.0, 4.0]),
    "min_rep_deg": ("min_rep_deg", [10.0, 15.0, 20.0, 30.0]),
}


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def bag_to_csv(bag: Path, csv: Path, force: bool) -> Path:
    if csv.exists() and not force:
        return csv
    df = read_imu_bag(bag)
    csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv, index=False)
    log(f"  converted {bag.name} -> {csv} ({len(df)} samples, {df['time'].iloc[-1]:.1f} s)")
    return csv


def load_real(csv: Path) -> pd.DataFrame:
    # The VectorNav driver publishes SI units (see mcap_to_csv.py), so don't guess.
    return load_imu_csv(csv, time_col="time", acc_cols=["acc_x", "acc_y", "acc_z"],
                        gyr_cols=["gyr_x", "gyr_y", "gyr_z"], time_unit="s",
                        acc_unit="m/s2", gyr_unit="rad/s")


def rest_stats(df: pd.DataFrame, window_s: float = 2.0) -> dict:
    """Bias and noise from the quietest `window_s` of a recording (lowest mean |gyr|).

    The imu_calibration bag is a motion calibration (the sensor moves the
    whole time), so it cannot give noise figures; every session's rest at
    the start can, as long as the window really is still (see gyr_norm_max).
    """
    t = df["time"].to_numpy()
    rate = (len(t) - 1) / (t[-1] - t[0])
    w = max(2, int(round(window_s * rate)))
    gyr = df[["gyr_x", "gyr_y", "gyr_z"]].to_numpy()
    gn = np.linalg.norm(gyr, axis=1)
    i0 = int(np.argmin(np.convolve(gn, np.ones(w) / w, mode="valid")))
    seg = df.iloc[i0:i0 + w]
    acc = seg[["acc_x", "acc_y", "acc_z"]].to_numpy()
    out = {"rate_hz": float(rate), "window_start_s": float(t[i0]), "window_s": float(w / rate),
           "gyr_norm_max": float(gn[i0:i0 + w].max()),
           "acc_norm_mean": float(np.linalg.norm(acc, axis=1).mean())}
    for c in ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]:
        out[f"{c}_mean"] = float(seg[c].mean())
        out[f"{c}_sd"] = float(seg[c].std(ddof=1))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE.parent / "FP-github/rsn-project/src/data"),
                    help="folder holding one rosbag2 folder per session")
    ap.add_argument("--reference", default=str(HERE / "poses/reference_good_form.npz"),
                    help="pose .npz of the good-form reference video")
    ap.add_argument("--csv-dir", default=str(HERE / "Vids"), help="where converted CSVs go")
    ap.add_argument("--out", default=str(HERE / "report"), help="output folder")
    ap.add_argument("--placement", default="right_upper_arm",
                    help="where the real IMU was worn (default: halfway shoulder -> elbow)")
    ap.add_argument("--reconvert", action="store_true", help="re-convert bags even if the CSV exists")
    ap.add_argument("--no-sensitivity", action="store_true")
    args = ap.parse_args(argv)

    data, out, csv_dir = Path(args.data), Path(args.out), Path(args.csv_dir)
    runs = out / "runs"
    runs.mkdir(parents=True, exist_ok=True)

    log(f"reference: {args.reference}")
    sim = simulate_imu(PoseSequence.load(args.reference), SimConfig(placement=args.placement))
    sim.to_csv(out / "reference_simulated_imu.csv", index=False)

    rows, reals = [], {}
    for name, label in SESSIONS.items():
        log(f"\n=== {name} ===")
        row = {"session": name, "label": label, "ok": False}
        try:
            real = load_real(bag_to_csv(data / name, csv_dir / f"{name}.csv", args.reconvert))
            reals[name] = real
            res = compare_reps(sim, real, RepConfig(), out_dir=runs / name)
            sc = score_reps(res)
            save_score(sc, runs / name / "score.json")
            (runs / name / "reps_table.txt").write_text(reps_table(res))
            s = res.summary
            row.update(ok=True, reps=s["attempt_reps"], partial=s["attempt_partial"],
                       score=sc["session"]["score"], grade=sc["grade"], weakest=sc["weakest"],
                       **{f"score_{k}": sc["session"][k] for k in ("rom", "shape", "smoothness", "tempo")},
                       peak_deg=s["peak_deg"]["attempt"]["mean"],
                       peak_deg_sd=s["peak_deg"]["attempt"]["sd"],
                       template_peak_deg=s["peak_deg"]["template"],
                       duration_s=s["duration_s"]["attempt"]["mean"],
                       speed_peaks=s["speed_peaks"]["attempt"]["mean"],
                       shape_err_deg=s["shape_err_deg"]["mean"],
                       shape_err_deg_sd=s["shape_err_deg"]["sd"],
                       tempo_ratio=s["tempo_ratio"]["mean"],
                       mounting_residual_deg=res.mounting_residual_deg,
                       **{f"r_{c}": m["pearson_r"] for c, m in res.per_channel.items()})
            log(f"  score {row['score']:.1f} ({row['grade']}), {row['reps']} reps, weakest: {row['weakest']}")
        except Exception as e:  # keep going: one bad session shouldn't stop the batch
            row["error"] = f"{type(e).__name__}: {e}"
            log(f"  FAILED: {row['error']}")
            traceback.print_exc()
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)

    pd.DataFrame([{"session": n, "label": SESSIONS[n], **rest_stats(r)} for n, r in reals.items()]) \
        .to_csv(out / "rest_noise.csv", index=False)
    log("\nwrote rest_noise.csv (bias / noise from each session's quietest 2 s)")

    if not args.no_sensitivity:
        log("\n=== sensitivity ===")
        sens = []
        for sweep, (attr, values) in SWEEPS.items():
            for v in values:
                for name, real in reals.items():
                    cfg = RepConfig()
                    setattr(cfg, attr, v)
                    r = {"sweep": sweep, "value": v, "session": name, "label": SESSIONS[name]}
                    try:
                        sc = score_reps(compare_reps(sim, real, cfg))
                        r.update(score=sc["session"]["score"],
                                 reps=len(sc["reps"]),
                                 **{f"score_{k}": sc["session"][k]
                                    for k in ("rom", "shape", "smoothness", "tempo")})
                    except Exception as e:
                        r["error"] = f"{type(e).__name__}: {e}"
                    sens.append(r)
            log(f"  {sweep}: done")
        pd.DataFrame(sens).to_csv(out / "sensitivity.csv", index=False)

    failed = [r["session"] for r in rows if not r["ok"]]
    log(f"\nwrote {out}. " + (f"FAILED sessions: {failed}" if failed else "all sessions ran."))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
