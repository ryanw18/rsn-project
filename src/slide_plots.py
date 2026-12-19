"""
Results-focused report plots for the RSN IMU lateral-raise project.

Generates 4 clean, focused figures in src/slide_plots/:
    1. classification_confusion.png - 2x2 rep-level confusion matrix (85 test reps)
    2. check_breakdown.png          - Failure rate (%) per form check across test sets
    3. height_accuracy.png          - Peak elevation (deg) for Good Form vs. Too Low / Too High
    4. fast_choppy_vs_good.png      - Rep trajectories & tempo for Good Form vs. Fast & Choppy

Usage:
    python src/slide_plots.py                        # generate all 4 plots
    python src/slide_plots.py height tempo           # generate specific plots
"""
import argparse
import os

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import numpy as np

from analyze_bags import load_bag, score_bag
from kinematics import learn_raise_direction
from scorer import CHECKS, FormThresholds

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "slide_plots")

BG = "#FBFBF8"
INK = "#14213D"
MUTED = "#52606D"
GOOD = "#2A9D8F"
BAD = "#E63946"
WARN = "#E9C46A"

REF_BAG = "good_form_1"

TEST_BAGS = [
    ("good_form_2", "Good Form (Test 1)"),
    ("good_form_stable_1", "Good Form (Test 2)"),
    ("good_form_stable_2", "Good Form (Test 3)"),
    ("too_high", "Too High"),
    ("too_low", "Too Low"),
    ("fast_choppy", "Fast & Choppy"),
    ("rotated_or_wrong_plane", "Wrong Plane / Rotated"),
    ("bad_form_stable_1", "Mixed Bad Form"),
]

GOOD_BAGS = {"good_form_2", "good_form_stable_1", "good_form_stable_2"}


def _style(ax, fig=None):
    if fig is not None:
        fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#9AA5B1")
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def _prepare_dataset():
    """Learn reference raise direction from good_form_1, then score all test bags."""
    ref = load_bag(REF_BAG)
    ref_dir = learn_raise_direction(ref["elev"], ref["v_arm"], ref["up"], ref["r_rest"])

    scored = {}
    for name, _ in TEST_BAGS:
        b = load_bag(name)
        _, _, reps, summary = score_bag(b, ref_dir)
        scored[name] = {"t": b["t"], "elev": b["elev"], "reps": reps, "summary": summary}
    return scored


def plot_classification_confusion(scored):
    """Plot 1: 2x2 rep-level confusion matrix across all 7 test recordings."""
    tp = fn = fp = tn = 0
    for bag, _ in TEST_BAGS:
        s = scored[bag]["summary"]
        good, total = s["good_reps"], s["total_reps"]
        if bag in GOOD_BAGS:
            tp += good
            fn += total - good
        else:
            fp += good
            tn += total - good

    mat = np.array([[tp, fn], [fp, tn]], dtype=float)
    row_pcts = mat / mat.sum(axis=1, keepdims=True)
    acc = 100.0 * (tp + tn) / mat.sum()

    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    # Color correct diagonal in teal, off-diagonal in muted red/light gray
    cell_colors = np.array([
        [row_pcts[0, 0], 1.0 - row_pcts[0, 1]],
        [1.0 - row_pcts[1, 0], row_pcts[1, 1]],
    ])
    cmap = LinearSegmentedColormap.from_list("conf", ["#FDE8E8", "#E6F4F1", GOOD])
    ax.imshow(cell_colors, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")

    for i in range(2):
        for j in range(2):
            cnt = int(mat[i, j])
            pct = 100.0 * row_pcts[i, j]
            is_diag = i == j
            txt_col = "white" if (is_diag and row_pcts[i, j] > 0.7) else INK
            ax.text(j, i, f"{cnt} reps\n({pct:.1f}%)", ha="center", va="center",
                    fontsize=12.5, fontweight="bold" if is_diag else "normal", color=txt_col)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Predicted\nGood", "Predicted\nBad"], fontsize=10.5, fontweight="bold", color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Actual\nGood Form", "Actual\nBad Form"], fontsize=10.5, fontweight="bold", color=INK)
    ax.set_xticks([-0.5, 0.5, 1.5], minor=True)
    ax.set_yticks([-0.5, 0.5, 1.5], minor=True)
    ax.grid(which="minor", color="#FFFFFF", lw=4)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_title(f"Rep-Level Classification Accuracy: {acc:.1f}% ({tp + tn}/{int(mat.sum())} reps)",
                 fontsize=12, fontweight="bold", color=INK, pad=22)
    fig.tight_layout()
    return fig


def plot_check_breakdown(scored):
    """Plot 2: Compact portrait failure-rate (%) heatmap with Good Form pooled and 0% muted."""
    groups = [
        ("Good Form\n(Tests 1–3)", ["good_form_2", "good_form_stable_1", "good_form_stable_2"]),
        ("Too High", ["too_high"]),
        ("Too Low", ["too_low"]),
        ("Wrong Plane\n/ Rotated", ["rotated_or_wrong_plane"]),
        ("Fast &\nChoppy", ["fast_choppy"]),
        ("Mixed\nBad Form", ["bad_form_stable_1"]),
    ]

    n_cols, n_rows = len(groups), len(CHECKS)
    fail_rates = np.zeros((n_rows, n_cols))
    col_labels = [label for label, _ in groups]
    cell_text = [[""] * n_cols for _ in range(n_rows)]

    for c_idx, (_, bags) in enumerate(groups):
        results = [res for b in bags for res in scored[b]["summary"]["rep_results"]]
        for r_idx, check in enumerate(CHECKS):
            vals = [res["checks"][check]["passed"] for res in results
                    if res["checks"][check]["passed"] is not None]
            if vals:
                failed = sum(not bool(v) for v in vals)
                rate = 100.0 * failed / len(vals)
                fail_rates[r_idx, c_idx] = rate
                cell_text[r_idx][c_idx] = f"{rate:.0f}%" if failed else "—"
            else:
                fail_rates[r_idx, c_idx] = np.nan
                cell_text[r_idx][c_idx] = "N/A"

    cmap = LinearSegmentedColormap.from_list("fail", ["#F4F5F7", "#F8C8C4", BAD])
    fig, ax = plt.subplots(figsize=(6.8, 5.8), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    ax.imshow(fail_rates, cmap=cmap, vmin=0.0, vmax=100.0, aspect="auto")
    for i in range(n_rows):
        for j in range(n_cols):
            val = fail_rates[i, j]
            if np.isnan(val) or val == 0:
                txt_col, weight = "#9AA5B1", "normal"
            elif val >= 55:
                txt_col, weight = "white", "bold"
            else:
                txt_col, weight = INK, "bold"
            ax.text(j, i, cell_text[i][j], ha="center", va="center",
                    color=txt_col, fontsize=10.5, fontweight=weight)

    row_checks = ["Height", "Plane", "Arm Rotation", "Raise Speed", "Lowering Speed", "Smoothness"]
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(col_labels, fontsize=9.5, fontweight="bold", color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(row_checks, fontsize=10.5, fontweight="bold", color=INK)

    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="#FFFFFF", lw=3.5)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_title("Failure Rate by Form Check (— = 0% failed)", fontsize=12, fontweight="bold", color=INK, pad=22)
    fig.tight_layout()
    return fig


def plot_height_accuracy(scored):
    """Plot 4: Peak arm elevation (deg) for Good Form vs. Too Low & Too High."""
    cfg = FormThresholds()
    groups = [
        ("Good Form\n(Tests 1–3)", ["good_form_2", "good_form_stable_1", "good_form_stable_2"]),
        ("Too Low", ["too_low"]),
        ("Too High", ["too_high"]),
    ]

    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=200)
    _style(ax, fig)
    ax.axvspan(cfg.min_elev_deg, cfg.max_elev_deg, color=GOOD, alpha=0.14,
               label=f"Target height ({cfg.min_elev_deg:.0f}–{cfg.max_elev_deg:.0f}°)")

    rng = np.random.default_rng(7)
    for idx, (label, bags) in enumerate(groups):
        vals = [r["max_elev_deg"] for b in bags for r in scored[b]["reps"]]
        cols = [GOOD if cfg.min_elev_deg <= v <= cfg.max_elev_deg else BAD for v in vals]
        jitter = rng.uniform(-0.15, 0.15, size=len(vals))
        ax.scatter(vals, idx + jitter, c=cols, s=55, alpha=0.88, edgecolors="white", lw=0.7, zorder=3)
        med = float(np.median(vals))
        ax.plot([med, med], [idx - 0.25, idx + 0.25], color=INK, lw=2.4, zorder=4)
        ax.text(med, idx - 0.31, f"median {med:.0f}°", ha="center", va="bottom",
                fontsize=9, fontweight="bold", color=INK)

    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([g[0] for g in groups], fontsize=10.5, fontweight="bold", color=INK)
    ax.invert_yaxis()
    ax.set_xlim(40, 140)
    ax.set_ylim(len(groups) - 0.45, -0.65)
    ax.set_xlabel("Peak Arm Elevation (deg)", fontsize=10.5)
    ax.set_title("Arm Height Discrimination", fontsize=12.5, fontweight="bold", pad=10)
    ax.grid(axis="x", color="#E4E7EB", lw=0.7)
    ax.legend(
        handles=[
            Patch(color=GOOD, alpha=0.2, label=f"Target range ({cfg.min_elev_deg:.0f}–{cfg.max_elev_deg:.0f}°)"),
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=GOOD, markersize=7.5, label="Passed"),
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=BAD, markersize=7.5, label="Failed"),
        ],
        loc="upper right", fontsize=9, frameon=False,
    )
    fig.tight_layout()
    return fig


def plot_fast_choppy(scored):
    """Plot 4: Overlaid rep trajectories and raise/lowering tempo for Good Form vs. Fast & Choppy."""
    cfg = FormThresholds()
    good_bags = ["good_form_2", "good_form_stable_1", "good_form_stable_2"]

    fig, (ax_wave, ax_tempo) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=200)
    fig.patch.set_facecolor(BG)
    _style(ax_wave)
    _style(ax_tempo)

    # Left: overlaid rep elevation curves aligned to rep start (t - start_s)
    for b_idx, b in enumerate(good_bags):
        t, elev = scored[b]["t"], scored[b]["elev"]
        for r_idx, r in enumerate(scored[b]["reps"]):
            mask = (t >= r["start_s"]) & (t <= r["end_s"])
            ax_wave.plot(t[mask] - r["start_s"], elev[mask], color=GOOD, alpha=0.35, lw=1.4,
                         label="Good Form (34 reps)" if (b_idx == 0 and r_idx == 0) else None)

    t_fc, elev_fc = scored["fast_choppy"]["t"], scored["fast_choppy"]["elev"]
    for r_idx, r in enumerate(scored["fast_choppy"]["reps"]):
        mask = (t_fc >= r["start_s"]) & (t_fc <= r["end_s"])
        ax_wave.plot(t_fc[mask] - r["start_s"], elev_fc[mask], color=BAD, alpha=0.55, lw=1.6,
                     label="Fast & Choppy (13 reps)" if r_idx == 0 else None)

    ax_wave.set_xlim(0, 5.5)
    ax_wave.set_ylim(15, 108)
    ax_wave.set_xlabel("Time Since Rep Start (s)", fontsize=10.5)
    ax_wave.set_ylabel("Arm Elevation (deg)", fontsize=10.5)
    ax_wave.set_title("Rep Shape: Smooth & Controlled vs. Fast & Choppy", fontsize=11.5, fontweight="bold", pad=10)
    ax_wave.grid(color="#E4E7EB", lw=0.7)
    ax_wave.legend(loc="upper right", fontsize=9, frameon=False)

    # Right: raise time vs lowering time scatter with controlled-tempo zone
    ax_tempo.add_patch(plt.Rectangle(
        (cfg.min_concentric_s, cfg.min_eccentric_s), 3.0, 3.0,
        color=GOOD, alpha=0.14, label="Controlled tempo zone",
    ))
    ax_tempo.axvline(cfg.min_concentric_s, color=GOOD, ls="--", lw=1.1, alpha=0.7)
    ax_tempo.axhline(cfg.min_eccentric_s, color=GOOD, ls="--", lw=1.1, alpha=0.7)

    good_con = [r["concentric_s"] for b in good_bags for r in scored[b]["reps"]]
    good_ecc = [r["eccentric_s"] for b in good_bags for r in scored[b]["reps"]]
    fc_con = [r["concentric_s"] for r in scored["fast_choppy"]["reps"]]
    fc_ecc = [r["eccentric_s"] for r in scored["fast_choppy"]["reps"]]

    ax_tempo.scatter(good_con, good_ecc, c=GOOD, s=55, alpha=0.88, edgecolors="white", lw=0.7,
                     zorder=3, label="Good Form")
    ax_tempo.scatter(fc_con, fc_ecc, c=BAD, s=55, alpha=0.88, edgecolors="white", lw=0.7,
                     zorder=4, label="Fast & Choppy")

    ax_tempo.text(0.25, 0.25, "Rushed", fontsize=9.5, fontweight="bold", color=BAD, alpha=0.85)
    ax_tempo.text(1.75, 2.75, "Controlled", fontsize=9.5, fontweight="bold", color=GOOD)
    ax_tempo.set_xlim(0.15, 2.8)
    ax_tempo.set_ylim(0.15, 3.3)
    ax_tempo.set_xlabel("Raise Time (s, 10%→90% peak)", fontsize=10.5)
    ax_tempo.set_ylabel("Lowering Time (s, 90%→10% peak)", fontsize=10.5)
    ax_tempo.set_title("Tempo Discrimination", fontsize=11.5, fontweight="bold", pad=10)
    ax_tempo.grid(color="#E4E7EB", lw=0.7)
    ax_tempo.legend(loc="lower right", fontsize=9, frameon=False)

    fig.tight_layout()
    return fig


PLOTS = {
    "confusion": ("classification_confusion.png", plot_classification_confusion),
    "checks": ("check_breakdown.png", plot_check_breakdown),
    "height": ("height_accuracy.png", plot_height_accuracy),
    "tempo": ("fast_choppy_vs_good.png", plot_fast_choppy),
}


def main():
    ap = argparse.ArgumentParser(description="Generate results-focused report plots.")
    ap.add_argument("plots", nargs="*", choices=list(PLOTS), help="which plots to generate (default: all)")
    ap.add_argument("--out-dir", default=OUT_DIR, help="output directory for PNGs")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    scored = _prepare_dataset()

    for key in args.plots or PLOTS:
        filename, fn = PLOTS[key]
        fig = fn(scored)
        path = os.path.join(args.out_dir, filename)
        fig.savefig(path, facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
