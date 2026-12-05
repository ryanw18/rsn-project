"""Command line interface:  python -m imu_sim <command> ...

  placements                      list the body segments a sensor can be placed on
  extract  VIDEO                  video -> pose landmarks (.npz)
  simulate VIDEO|POSE.npz         landmarks -> simulated IMU CSV
  compare  SIM.csv REAL.csv       simulated vs real IMU -> metrics + plots
  score    REPS.json              0-100 form score from a reps-mode result
  run      VIDEO REAL.csv         all of the above in one go

compare/run --mode:
  reps  (default) rep by rep, tempo-independent: for a reference video and an
        IMU recording made separately (different tempo, number of reps)
  sync  one fixed time offset: for video and IMU recorded at the same time
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .compare import CompareConfig, compare, summary_table
from .imu_io import load_imu_csv
from .pose import PoseSequence, extract_pose
from .reps import RepConfig, compare_reps, reps_table
from .score import save_score, score_reps, score_table
from .skeleton import PLACEMENTS
from .virtual_imu import SimConfig, simulate_imu


def _add_extract_args(p):
    p.add_argument("--model", default="full", choices=["lite", "full", "heavy"],
                   help="MediaPipe pose model (heavy = most accurate, slowest)")
    p.add_argument("--preview", help="write an .mp4 with the tracked skeleton drawn on it")
    p.add_argument("--fps", type=float, help="override the video frame rate")


def _add_sim_args(p):
    p.add_argument("--placement", "-p", default="right_forearm", choices=sorted(PLACEMENTS),
                   help="body segment the IMU is attached to (default right_forearm)")
    p.add_argument("--rate", type=float, default=100.0, help="output sample rate, Hz")
    p.add_argument("--cutoff", type=float, default=6.0,
                   help="low-pass cutoff for landmark trajectories, Hz (default 6)")
    p.add_argument("--no-root-motion", action="store_true",
                   help="do not add whole-body translation estimated from the image")
    p.add_argument("--gravity", type=float, nargs=3, metavar=("GX", "GY", "GZ"),
                   help="gravity vector in MediaPipe world coords (default 0 9.80665 0, i.e. image-down)")


def _add_imu_args(p):
    g = p.add_argument_group("real IMU CSV format (auto-detected when omitted)")
    g.add_argument("--time-col")
    g.add_argument("--acc-cols", nargs=3)
    g.add_argument("--gyr-cols", nargs=3)
    g.add_argument("--time-unit", default="auto", choices=["auto", "s", "ms", "us", "ns"])
    g.add_argument("--acc-unit", default="auto", choices=["auto", "g", "m/s2"])
    g.add_argument("--gyr-unit", default="auto", choices=["auto", "rad/s", "deg/s"])
    g.add_argument("--imu-rate", type=float, help="IMU sample rate if the CSV has no time column")


def _add_cmp_args(p):
    g = p.add_argument_group("comparison")
    g.add_argument("--mode", default="reps", choices=["reps", "sync"],
                   help="reps (default): rep by rep, tempo-independent, for separate recordings; "
                        "sync: one fixed time offset, for video and IMU recorded together")
    g.add_argument("--offset", type=float,
                   help="known sync offset in s (real time = video time + offset); estimated if omitted")
    g.add_argument("--max-lag", type=float, help="limit the offset search to +/- this many seconds")
    g.add_argument("--no-axis-align", action="store_true",
                   help="assume the IMU axes already match the segment axes")
    g.add_argument("--keep-gyro-bias", action="store_true", help="do not remove a constant gyro bias")
    g.add_argument("--compare-cutoff", type=float, default=None,
                   help="low-pass for both signals before comparing, Hz "
                        "(default: 2 in reps mode, same as --cutoff in sync mode)")
    g.add_argument("--min-rep-deg", type=float, default=20.0,
                   help="reps mode: smallest movement from rest that counts as a rep, deg")


def _load_pose(path: str, args) -> PoseSequence:
    if Path(path).suffix.lower() == ".npz":
        return PoseSequence.load(path)
    print(f"[1/3] extracting pose from {path}", file=sys.stderr)
    return extract_pose(path, model=getattr(args, "model", "full"),
                        preview_path=getattr(args, "preview", None),
                        fps_override=getattr(args, "fps", None))


def _sim_config(args) -> SimConfig:
    cfg = SimConfig(placement=args.placement, rate=args.rate, cutoff=args.cutoff,
                    root_motion=not args.no_root_motion)
    if args.gravity:
        cfg.gravity = tuple(args.gravity)
    return cfg


def _cmp_config(args) -> CompareConfig:
    cutoff = args.compare_cutoff if args.compare_cutoff is not None else getattr(args, "cutoff", 6.0)
    return CompareConfig(rate=getattr(args, "rate", 100.0), cutoff=cutoff, offset=args.offset,
                         max_lag=args.max_lag, align_axes=not args.no_axis_align,
                         remove_gyro_bias=not args.keep_gyro_bias)


def _rep_config(args) -> RepConfig:
    cfg = RepConfig(rate=getattr(args, "rate", 100.0), align_axes=not args.no_axis_align,
                    min_rep_deg=args.min_rep_deg)
    if args.compare_cutoff is not None:
        cfg.cutoff = args.compare_cutoff
    if getattr(args, "gravity", None):
        cfg.gravity = tuple(args.gravity)
    return cfg


def _compare(sim: pd.DataFrame, real: pd.DataFrame, args, out) -> None:
    if args.mode == "reps":
        res = compare_reps(sim, real, _rep_config(args), out_dir=out)
        print(reps_table(res))
        sc = score_reps(res)
        print("\n" + score_table(sc))
        if out is not None:
            save_score(sc, Path(out) / "score.json")
    else:
        res = compare(sim, real, _cmp_config(args), out_dir=out)
        print(summary_table(res))


def _load_real(path: str, args) -> pd.DataFrame:
    return load_imu_csv(path, time_col=args.time_col, acc_cols=args.acc_cols,
                        gyr_cols=args.gyr_cols, time_unit=args.time_unit,
                        acc_unit=args.acc_unit, gyr_unit=args.gyr_unit, rate=args.imu_rate)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m imu_sim", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("placements", help="list available sensor placements")

    p = sub.add_parser("extract", help="video -> pose landmarks (.npz)")
    p.add_argument("video")
    p.add_argument("-o", "--out", help="output .npz (default: <video>.pose.npz)")
    _add_extract_args(p)

    p = sub.add_parser("simulate", help="video or pose .npz -> simulated IMU CSV")
    p.add_argument("input", help="video file or .npz from 'extract'")
    p.add_argument("-o", "--out", help="output CSV (default: <input>.<placement>.imu.csv)")
    p.add_argument("--plot", action="store_true", help="also save a PNG of the simulated signals")
    _add_extract_args(p)
    _add_sim_args(p)

    p = sub.add_parser("compare", help="simulated CSV vs real IMU CSV")
    p.add_argument("simulated")
    p.add_argument("real")
    p.add_argument("-o", "--out", default="comparison", help="output folder")
    p.add_argument("--rate", type=float, default=100.0, help="common sample rate, Hz")
    p.add_argument("--cutoff", type=float, default=6.0, help="low-pass for both signals, Hz")
    _add_imu_args(p)
    _add_cmp_args(p)

    p = sub.add_parser("score", help="0-100 form score from an existing reps.json")
    p.add_argument("reps_json", help="reps.json written by compare/run in reps mode")

    p = sub.add_parser("run", help="video + real IMU CSV -> full comparison")
    p.add_argument("video", help="video file (or pose .npz)")
    p.add_argument("real", help="real IMU CSV")
    p.add_argument("-o", "--out", default="results", help="output folder")
    _add_extract_args(p)
    _add_sim_args(p)
    _add_imu_args(p)
    _add_cmp_args(p)

    args = ap.parse_args(argv)

    if args.cmd == "placements":
        for name, pl in sorted(PLACEMENTS.items()):
            print(f"  {name:<18} {pl.description}")
        return 0

    if args.cmd == "extract":
        seq = extract_pose(args.video, model=args.model, preview_path=args.preview,
                           fps_override=args.fps)
        out = args.out or str(Path(args.video).with_suffix(".pose.npz"))
        seq.save(out)
        print(f"saved {out}")
        return 0

    if args.cmd == "simulate":
        pose = _load_pose(args.input, args)
        df = simulate_imu(pose, _sim_config(args))
        stem = Path(args.input).with_suffix("")
        out = Path(args.out or f"{stem}.{args.placement}.imu.csv")
        df.to_csv(out, index=False)
        if args.plot:
            from .plots import plot_simulated
            plot_simulated(df, out.with_suffix(".png"))
        print(f"saved {out} ({len(df)} samples at {args.rate:g} Hz)")
        return 0

    if args.cmd == "score":
        import json
        print(score_table(score_reps(json.loads(Path(args.reps_json).read_text()))))
        return 0

    if args.cmd == "compare":
        sim = pd.read_csv(args.simulated)
        real = _load_real(args.real, args)
        _compare(sim, real, args, args.out)
        return 0

    if args.cmd == "run":
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        if args.preview is None and Path(args.video).suffix.lower() != ".npz":
            args.preview = str(out / "pose_preview.mp4")
        pose = _load_pose(args.video, args)
        if Path(args.video).suffix.lower() != ".npz":
            pose.save(out / "pose.npz")
        print(f"[2/3] simulating IMU on '{args.placement}'", file=sys.stderr)
        sim = simulate_imu(pose, _sim_config(args))
        sim.to_csv(out / "simulated_imu.csv", index=False)
        from .plots import plot_simulated
        plot_simulated(sim, out / "simulated_imu.png")
        print("[3/3] comparing with real IMU", file=sys.stderr)
        real = _load_real(args.real, args)
        _compare(sim, real, args, out)
        return 0
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)
