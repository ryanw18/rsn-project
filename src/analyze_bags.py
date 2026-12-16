import argparse
import json
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from scorer import evaluate_set, FormThresholds, CHECKS
from bag_reader import read_bag
from kinematics import (
    get_rotations,
    find_initial_rest,
    auto_find_initial_rest,
    learn_raise_direction,
    combine_raise_directions,
    calculate_elevation_angle,
    calculate_plane_drift,
    calculate_arm_twist,
    segment_reps,
    plot_pipeline,
)

GOOD, BAD, UNKNOWN = "tab:green", "tab:red", "0.6"


def plot_form_report(name, t, elev, plane, twist, reps, summary, cfg=FormThresholds()):
    """
    Per-recording report: in each panel a rep is green if it passed that panel's
      check and red if it failed it, so you can see exactly which criteria each rep broke
      Top three rows: arm height, plane drift and arm rotation vs allowed ranges
      Middle row: raising time, lowering time, smoothness
      Bottom: checklist of every check for every rep
    """
    results = summary["rep_results"]
    nums = [r["rep"] for r in reps]

    def colors_for(check):
        return [GOOD if res["checks"][check]["passed"] else UNKNOWN if res["checks"][check]["passed"] is None
                else BAD for res in results]

    c_elev, c_plane, c_twist = colors_for("Height"), colors_for("Plane"), colors_for("Arm rotation")

    fig = plt.figure(figsize=(14, 16))
    gs = fig.add_gridspec(5, 3, height_ratios=[1.3, 1, 1, 1, 1.5 + 0.12 * len(reps)])
    ax_el = fig.add_subplot(gs[0, :])
    ax_pl = fig.add_subplot(gs[1, :], sharex=ax_el)
    ax_tw = fig.add_subplot(gs[2, :], sharex=ax_el)
    ax_co = fig.add_subplot(gs[3, 0])
    ax_ec = fig.add_subplot(gs[3, 1])
    ax_sm = fig.add_subplot(gs[3, 2])
    ax_ck = fig.add_subplot(gs[4, :])

    fig.suptitle(f"{name}: {summary['good_reps']}/{summary['total_reps']} reps with good form", fontsize=14)

    def timeseries(ax, signal, colors, lo, hi, value_key, ylabel, title, ylim):
        ax.axhspan(lo, hi, color=GOOD, alpha=0.12)
        ax.axhline(0 if lo < 0 else lo, color="k", ls="--", alpha=0.3)
        ax.plot(t, signal, color="0.25", lw=1.2)
        for r, c in zip(reps, colors):
            ax.axvspan(r["start_s"], r["end_s"], color=c, alpha=0.15)
            if np.isfinite(r[value_key]):
                ax.plot([r["peak_s"]], [r[value_key]], "o", color=c, ms=7)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(*ylim)

    # --- Height ---
    ax_el.axhspan(cfg.min_elev_deg, cfg.max_elev_deg, color=GOOD, alpha=0.12)
    ax_el.plot(t, elev, color="0.25", lw=1.3)
    for r, c in zip(reps, c_elev):
        ax_el.axvspan(r["start_s"], r["end_s"], color=c, alpha=0.15)
        ax_el.plot(r["peak_s"], r["max_elev_deg"], "v", color=c, ms=8)
        ax_el.annotate(f"{r['rep']}\n{r['max_elev_deg']:.0f}°", (r["peak_s"], r["max_elev_deg"]),
                       textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color=c)
    ax_el.set_ylabel("Arm elevation (deg)")
    ax_el.set_title("Height: each rep's peak should land in the green band", fontsize=10)
    ax_el.set_ylim(top=max(np.nanmax(elev) * 1.2, cfg.max_elev_deg + 20))
    ax_el.legend(handles=[
        Patch(color=GOOD, alpha=0.2, label=f"Allowed range ({cfg.min_elev_deg:.0f}–{cfg.max_elev_deg:.0f}°)"),
        Patch(color=GOOD, alpha=0.4, label="Rep passed this check"),
        Patch(color=BAD, alpha=0.4, label="Rep failed this check"),
    ], loc="upper left", ncol=3, fontsize=8)

    # Plane drift
    lim = max(40, np.nanmax(np.abs(plane)) * 1.1)
    timeseries(ax_pl, plane, c_plane, -cfg.max_plane_drift_deg, cfg.max_plane_drift_deg, "plane_drift_deg",
               "Plane drift (deg)",
               f"Plane: sideways drift from your good-form raise direction (dots = per-rep median; allowed ±{cfg.max_plane_drift_deg:.0f}°)",
               (-lim, lim))

    # Arm rotation
    lim = max(60, np.nanmax(np.abs(twist)) * 1.1)
    timeseries(ax_tw, twist, c_twist, -cfg.max_arm_twist_deg, cfg.max_arm_twist_deg, "arm_twist_deg",
               "Arm twist (deg)",
               f"Arm rotation: twist about the arm's own axis, e.g. thumb up vs. down (dots = per-rep median; allowed ±{cfg.max_arm_twist_deg:.0f}°)",
               (-lim, lim))
    ax_tw.set_xlabel("Time (s)")

    # Per-rep
    def bars(ax, vals, check, title, ylabel, limit, limit_label):
        ax.bar(nums, vals, color=colors_for(check))
        ax.axhline(limit, color="k", ls="--", label=limit_label)
        ax.legend(fontsize=8, loc="upper right")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Rep #")
        ax.set_ylabel(ylabel)

    bars(ax_co, [r["concentric_s"] for r in reps], "Raise speed", "Raising time (too fast = rushed)", "Seconds",
         cfg.min_concentric_s, f"Minimum {cfg.min_concentric_s:.1f} s")
    bars(ax_ec, [r["eccentric_s"] for r in reps], "Lowering speed", "Lowering time (too fast = rushed)", "Seconds",
         cfg.min_eccentric_s, f"Minimum {cfg.min_eccentric_s:.2f} s")
    bars(ax_sm, [r["smoothness_idx"] for r in reps], "Smoothness", "Smoothness index (high = jerky/swinging)", "Index",
         cfg.max_smoothness_idx, f"Maximum {cfg.max_smoothness_idx:.0f}")

    # one row per rep, one column per check
    n = len(reps)
    ax_ck.set_xlim(0, len(CHECKS))
    ax_ck.set_ylim(n, 0)
    for row, res in enumerate(results):
        for col, check in enumerate(CHECKS):
            c = res["checks"][check]
            color = GOOD if c["passed"] else UNKNOWN if c["passed"] is None else BAD
            ax_ck.add_patch(plt.Rectangle((col, row), 1, 1, color=color, alpha=0.35, ec="white", lw=2))
            ax_ck.text(col + 0.5, row + 0.5, ("✓ " if c["passed"] else "? " if c["passed"] is None else "✗ ")
                       + c["detail"].replace(" OK", ""), ha="center", va="center", fontsize=7.5)
    ax_ck.set_xticks(np.arange(len(CHECKS)) + 0.5)
    ax_ck.set_xticklabels(CHECKS)
    ax_ck.xaxis.tick_top()
    ax_ck.set_yticks(np.arange(n) + 0.5)
    ax_ck.set_yticklabels([f"Rep {r['rep']}: {'GOOD' if r['good'] else 'BAD'}" for r in results])
    for lbl, res in zip(ax_ck.get_yticklabels(), results):
        lbl.set_color(GOOD if res["good"] else BAD)
        lbl.set_fontweight("bold")
    ax_ck.tick_params(length=0)
    for sp in ax_ck.spines.values():
        sp.set_visible(False)
    ax_ck.set_title("Checklist: a rep is GOOD only if every check passes", fontsize=10, pad=24)

    # count of failures per check under the figure
    fails = {c: sum(res["checks"][c]["passed"] is False for res in results) for c in CHECKS}
    text = "Failed checks: " + (", ".join(f"{c} ×{v}" for c, v in fails.items() if v) or "none")
    fig.text(0.5, 0.005, text, ha="center", fontsize=11)

    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    return fig


HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
CAL_PATH = os.path.join(HERE, "config", "mag_cal.json")
MIN_REPS = 3  # fewer = unusable set
DEFAULT_REFS = ["good_form_1", "good_form_stable_1"]
DEFAULT_TESTS = ["good_form_2", "good_form_stable_2", "bad_form_stable_1",
                 "too_high", "too_low", "fast_choppy", "rotated_or_wrong_plane"]


def load_bag(name, rest_thr=None):
    """Runs a bag through rest detection and elevation. Returns a dict of the intermediate signals."""
    path = name if os.path.isdir(name) else os.path.join(DATA_DIR, name)
    t, acc, gyr, mag_cal, quat = get_rotations(path, cal_path=CAL_PATH)
    if rest_thr is None:
        rest, thr = auto_find_initial_rest(t, gyr)
        print(f"  rest threshold (auto): {thr} rad/s")
    else:
        rest, thr = find_initial_rest(t, gyr, threshold=rest_thr), rest_thr
    elev, v_arm, up, r_rest = calculate_elevation_angle(t, acc, quat, rest)
    return dict(path=path, t=t, acc=acc, gyr=gyr, mag_cal=mag_cal, quat=quat, rest=rest, thr=thr,
                elev=elev, v_arm=v_arm, up=up, r_rest=r_rest)


def score_bag(b, ref_dir):
    plane, _ = calculate_plane_drift(b["elev"], b["v_arm"], b["up"], b["r_rest"], reference_plane_local=ref_dir)
    twist = calculate_arm_twist(b["quat"], b["elev"], b["up"], b["r_rest"])
    reps = segment_reps(b["t"], b["gyr"], b["elev"], plane, twist)
    return plane, twist, reps, evaluate_set(reps)


def main():
    ap = argparse.ArgumentParser(description="Score IMU bag recordings against reference good-form bag(s).")
    ap.add_argument("--ref", nargs="+", default=DEFAULT_REFS, help="good-form bags that define the raise plane")
    ap.add_argument("--test", nargs="*", default=DEFAULT_TESTS, help="bags to evaluate")
    ap.add_argument("--load-ref", help="load the raise direction from this JSON instead of learning it from --ref")
    ap.add_argument("--save-ref", help="write the learned raise direction to this JSON")
    ap.add_argument("--rest-thr", nargs="*", default=[], metavar="BAG=RAD_S",
                    help="override the automatic rest threshold for a bag, e.g. too_low=0.25")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    overrides = {k: float(v) for k, v in (x.split("=") for x in args.rest_thr)}

    # Reference direction
    cache = {}
    if args.load_ref:
        with open(args.load_ref) as f:
            ref = json.load(f)
        ref_dir = np.array(ref["raise_dir_local"])
        ref_names = []
        print(f"Loaded reference from {args.load_ref} (built from {ref.get('sources')})")
    else:
        dirs, ref_names = [], []
        for name in args.ref:
            print(f"\n=== reference: {name} ===")
            try:
                cache[name] = load_bag(name, overrides.get(name))
                b = cache[name]
                dirs.append(learn_raise_direction(b["elev"], b["v_arm"], b["up"], b["r_rest"]))
                ref_names.append(name)
            except RuntimeError as e:
                print(f"  skipped: {e}")
        if not dirs:
            raise SystemExit("No usable reference bag, cannot continue.")
        ref_dir, spread = combine_raise_directions(dirs)
        print("\nReference raise direction (angle of each bag from the pooled direction):")
        for n, a in zip(ref_names, spread):
            print(f"  {n}: {a:.1f}°")
        if len(dirs) > 1:
            print("  -> this spread is roughly the plane error caused by re-mounting the sensor")
        if args.save_ref:
            with open(args.save_ref, "w") as f:
                json.dump({"raise_dir_local": ref_dir.tolist(), "sources": ref_names,
                           "spread_deg": spread.tolist()}, f, indent=2)
            print(f"  saved to {args.save_ref}")

    # Score every bag
    table = []
    for name in ref_names + [n for n in args.test if n not in ref_names]:
        is_ref = name in ref_names
        tag = "REFERENCE" if is_ref else "TEST"
        print(f"\n=== {name} [{tag}] ===")
        try:
            b = cache.get(name) or load_bag(name, overrides.get(name))
            plane, twist, reps, summary = score_bag(b, ref_dir)
        except RuntimeError as e:
            print(f"  skipped: {e}")
            table.append((name, tag, "unusable: " + str(e)))
            continue
        if summary["total_reps"] < MIN_REPS:
            print(f"  UNUSABLE: only {summary['total_reps']} rep(s) found (need {MIN_REPS}+)")
            table.append((name, tag, f"unusable: {summary['total_reps']} rep(s)"))
            continue

        print(f"{summary['good_reps']}/{summary['total_reps']} good reps")
        for res in summary["rep_results"]:
            status = "GOOD" if res["good"] else "BAD "
            print(f"  Rep {res['rep']:2d}: {status}  problems: {'; '.join(res['problems']) or 'none'}"
                  f"  |  fine: {'; '.join(res['passed']) or 'none'}")
        failed = {c: sum(r["checks"][c]["passed"] is False for r in summary["rep_results"]) for c in CHECKS}
        table.append((name, tag, f"{summary['good_reps']}/{summary['total_reps']} good"
                      + ("; failed: " + ", ".join(f"{c} x{v}" for c, v in failed.items() if v) if any(failed.values()) else "")))

        if not args.no_plots:
            if name == ref_names[0]:
                raw = read_bag(b["path"])
                mag_raw = np.column_stack([raw["mag_x"], raw["mag_y"], raw["mag_z"]])
                plot_pipeline(name, b["t"], b["acc"], b["gyr"], mag_raw, b["mag_cal"], b["quat"], b["rest"],
                              b["elev"], plane, reps, b["thr"], "pooled reference plane (heading-adjusted)")
            plot_form_report(name, b["t"], b["elev"], plane, twist, reps, summary)

    print("\n=== Summary ===")
    for name, tag, result in table:
        print(f"  {tag:9s} {name:26s} {result}")
    if not args.no_plots:
        plt.show()


if __name__ == "__main__":
    main()
