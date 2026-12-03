import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from scorer import evaluate_set, FormThresholds, CHECKS
from bag_reader import read_bag
from kinematics import (
    get_rotations,
    find_initial_rest,
    calculate_elevation_angle,
    calculate_plane_drift,
    calculate_arm_twist,
    segment_reps,
    plot_pipeline,
)

GOOD, BAD, UNKNOWN = "tab:green", "tab:red", "0.6"


def plot_form_report(name, t, elev, plane, twist, reps, summary, cfg=FormThresholds()):
    """
    Per-recording report with one color rule: in each panel a rep is green if it passed THAT panel's
    check and red if it failed it, so you can see exactly which criteria each rep broke.
      Top three rows (time axis): arm height, plane drift and arm rotation vs. their allowed ranges.
      Middle row (one bar per rep): raising time, lowering time, smoothness vs. their limits.
      Bottom: checklist of every check for every rep. The rep label is green only if ALL checks passed.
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

    # --- Plane drift ---
    lim = max(40, np.nanmax(np.abs(plane)) * 1.1)
    timeseries(ax_pl, plane, c_plane, -cfg.max_plane_drift_deg, cfg.max_plane_drift_deg, "plane_drift_deg",
               "Plane drift (deg)",
               f"Plane: sideways drift from your good-form raise direction (dots = per-rep median; allowed ±{cfg.max_plane_drift_deg:.0f}°)",
               (-lim, lim))

    # --- Arm rotation ---
    lim = max(60, np.nanmax(np.abs(twist)) * 1.1)
    timeseries(ax_tw, twist, c_twist, -cfg.max_arm_twist_deg, cfg.max_arm_twist_deg, "arm_twist_deg",
               "Arm twist (deg)",
               f"Arm rotation: twist about the arm's own axis, e.g. thumb up vs. down (dots = per-rep median; allowed ±{cfg.max_arm_twist_deg:.0f}°)",
               (-lim, lim))
    ax_tw.set_xlabel("Time (s)")

    # --- Per-rep bars ---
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

    # --- Checklist: one row per rep, one column per check ---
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

    # Count of failures per check, under the figure
    fails = {c: sum(res["checks"][c]["passed"] is False for res in results) for c in CHECKS}
    text = "Failed checks: " + (", ".join(f"{c} ×{v}" for c, v in fails.items() if v) or "none")
    fig.text(0.5, 0.005, text, ha="center", fontsize=11)

    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    return fig


if __name__ == "__main__":

    PIPELINE_DEMO = "good_form_1"  # the bag shown with every pipeline stage (also defines the reference plane)

    # Per-recording rest-detection thresholds (rad/s). good_form_1 must come first: it defines
    # the ideal raise direction that every other bag is compared against.
    bags = {
        "good_form_1": 0.15,
        "good_form_2": 0.15,
        "too_high": 0.15,
        "too_low": 0.25,
        "fast_choppy": 0.15,
        "rotated_or_wrong_plane": 0.15,
    }
    ref_dir = None  # ideal raise direction in the resting-sensor frame

    for name, thr in bags.items():
        print(f"\n=== {name} ===")
        try:
            t, acc, gyr, mag_cal, quat = get_rotations(f"data/{name}")
            rest = find_initial_rest(t, gyr, threshold=thr)
            elev, v_arm, up, r_rest_mean = calculate_elevation_angle(t, acc, quat, rest)

            first = ref_dir is None
            plane, ref_dir = calculate_plane_drift(elev, v_arm, up, r_rest_mean, reference_plane_local=ref_dir)
            twist = calculate_arm_twist(quat, elev, up, r_rest_mean)
            reps = segment_reps(t, gyr, elev, plane, twist)
            summary = evaluate_set(reps)
        except RuntimeError as e:
            print(f"  skipped: {e}")
            continue

        print(f"{summary['good_reps']}/{summary['total_reps']} good reps")
        for res in summary["rep_results"]:
            status = "GOOD" if res["good"] else "BAD "
            print(f"  Rep {res['rep']:2d}: {status}  problems: {'; '.join(res['problems']) or 'none'}"
                  f"  |  fine: {'; '.join(res['passed']) or 'none'}")

        # One plot walking through every pipeline stage, on a single good bag
        if name == PIPELINE_DEMO:
            raw = read_bag(f"data/{name}")
            mag_raw = np.column_stack([raw["mag_x"], raw["mag_y"], raw["mag_z"]])
            label = "learned from this bag" if first else "good_form_1 plane (heading-adjusted)"
            plot_pipeline(name, t, acc, gyr, mag_raw, mag_cal, quat, rest, elev, plane, reps, thr, label)

        # A focused form report for every bag
        plot_form_report(name, t, elev, plane, twist, reps, summary)

    plt.show()
