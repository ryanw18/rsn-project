"""Report figures and tables from the output of run_sessions.py.

    python report_figures.py [--out report]

Reads <out>/summary.csv, <out>/runs/*/{reps.csv,reps.json,score.json},
<out>/sensitivity.csv and <out>/rest_noise.csv, and writes each figure to
<out>/figs/ as PDF (vector, for LaTeX/Word) and PNG (300 dpi), plus tables
as CSV, Markdown and LaTeX.

Every session keeps the same colour in every figure, and every figure also
names the sessions on an axis or in a legend, so colour is never the only cue.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_sessions import HERE, SESSIONS, load_real

# ---- style (reference palette: categorical slots 1-6 in fixed order) ----
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
COLOR = dict(zip(SESSIONS, SLOTS))
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FULL_W = 6.5  # inches: text width of a one-column report page

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "lines.linewidth": 1.5, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def save(fig, figs: Path, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(figs / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print(f"  {name}.pdf/.png", file=sys.stderr)


def load_runs(out: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Per-rep features and per-rep scores of every attempt, plus reps.json per session."""
    feats, scores, js = [], [], {}
    for name in SESSIONS:
        run = out / "runs" / name
        if not (run / "reps.csv").exists():
            print(f"  (no results for {name}, skipped)", file=sys.stderr)
            continue
        d = pd.read_csv(run / "reps.csv")
        d = d[d["recording"].str.startswith("attempt")].assign(session=name)
        feats.append(d)
        sc = json.loads((run / "score.json").read_text())
        scores.append(pd.DataFrame(sc["reps"]).assign(session=name, rep=range(1, len(sc["reps"]) + 1)))
        js[name] = json.loads((run / "reps.json").read_text())
    return pd.concat(feats, ignore_index=True), pd.concat(scores, ignore_index=True), js


def session_axis(ax, names, vertical=True):
    labels = [SESSIONS[n] for n in names]
    if vertical:
        ax.set_xticks(range(len(names)), labels, rotation=30, ha="right")
        ax.grid(axis="x", visible=False)
    else:
        ax.set_yticks(range(len(names)), labels)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)


def strip(ax, df, col, names, jitter=0.12, seed=0):
    """Per-rep dots (session colour) with the session mean as a short ink bar."""
    rng = np.random.default_rng(seed)
    for i, n in enumerate(names):
        v = df.loc[df["session"] == n, col].dropna().to_numpy()
        if not len(v):
            continue
        ax.scatter(i + rng.uniform(-jitter, jitter, len(v)), v, s=22, color=COLOR[n],
                   edgecolor="white", linewidth=0.6, zorder=3)
        ax.plot([i - 0.28, i + 0.28], [v.mean()] * 2, color=INK, lw=1.6, zorder=4,
                solid_capstyle="round")


# ---------------------------------------------------------------- figures
def fig_scores(scores: pd.DataFrame, names, figs):
    comps = [("score", "Total"), ("rom", "ROM (40 %)"), ("shape", "Shape (30 %)"),
             ("smoothness", "Smooth. (20 %)"), ("tempo", "Tempo (10 %)")]
    fig, axes = plt.subplots(1, 5, figsize=(FULL_W, 2.3), sharey=True)
    rng = np.random.default_rng(1)
    for ax, (c, title) in zip(axes, comps):
        means = [scores.loc[scores["session"] == n, c].mean() for n in names]
        ax.barh(range(len(names)), means, height=0.6, color=[COLOR[n] for n in names],
                edgecolor="white", linewidth=1)
        for i, n in enumerate(names):
            v = scores.loc[scores["session"] == n, c].to_numpy()
            ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=5, color=INK, alpha=0.55,
                       linewidth=0, zorder=3)
            ax.text(108, i, f"{means[i]:.0f}", va="center", ha="left", fontsize=7.5, color=INK)
        ax.set_xlim(0, 128)
        ax.set_xticks([0, 50, 100])
        ax.spines["bottom"].set_bounds(0, 100)
        ax.set_title(title, fontsize=8.5)
        ax.grid(axis="y", visible=False)
    session_axis(axes[0], names, vertical=False)
    axes[2].set_xlabel("score (bar = session mean, dots = individual reps)")
    fig.subplots_adjust(wspace=0.35)
    save(fig, figs, "fig_scores")


def fig_peak(feats: pd.DataFrame, summary: pd.DataFrame, names, figs):
    fig, ax = plt.subplots(figsize=(FULL_W * 0.6, 2.6))
    tpl = summary["template_peak_deg"].dropna().iloc[0]
    ax.axhspan(tpl - 5, tpl + 5, color=GRID, alpha=0.7, lw=0, zorder=1)
    ax.axhline(tpl, color=INK2, ls="--", lw=1, zorder=2)
    strip(ax, feats, "peak_deg", names)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.12 * (hi - lo))  # headroom so the key never sits on data
    ax.text(0.01, 0.99, f"dashed = video template {tpl:.0f}°;  band = ±5° (full ROM marks)",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.5, color=INK2)
    session_axis(ax, names)
    ax.set_ylabel("peak elevation per rep (°)")
    save(fig, figs, "fig_peak_elevation")


def fig_features(feats: pd.DataFrame, summary: pd.DataFrame, names, figs):
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 4.4))
    a, b, c, d = axes.ravel()

    strip(a, feats, "shape_err_deg", names)
    a.axhline(2, color=INK2, ls=":", lw=1)
    a.set_ylabel("shape error after DTW (°)")
    a.set_title("a  Shape error per rep")

    strip(b, feats, "speed_peaks", names, jitter=0.2)
    b.axhline(2, color=INK2, ls=":", lw=1)
    b.set_ylabel("speed peaks per rep")
    b.set_title("b  Smoothness (2 = one raise + one lower)")
    b.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))

    strip(c, feats, "tempo_ratio", names)
    c.axhline(1, color=INK2, ls=":", lw=1)
    c.set_ylabel("duration / template duration")
    c.set_title("c  Tempo relative to the video")

    s = summary.set_index("session").loc[names]
    d.bar(range(len(names)), s["mounting_residual_deg"], width=0.6,
          color=[COLOR[n] for n in names], edgecolor="white", linewidth=1)
    for i, v in enumerate(s["mounting_residual_deg"]):
        d.text(i, v + 0.6, f"{v:.0f}°", ha="center", va="bottom", fontsize=7.5, color=INK)
    d.set_ylabel("'up' mismatch (°)")
    d.set_title("d  Mounting-fit residual (one per session)")

    for ax in axes.ravel():
        session_axis(ax, names)
    fig.tight_layout(h_pad=1.2)
    save(fig, figs, "fig_features")


def fig_overlay(js: dict, out: Path, csv_dir: Path, names, figs):
    from imu_sim.reps import RepConfig, _prepare, _segment
    cfg = RepConfig()
    sim = pd.read_csv(out / "reference_simulated_imu.csv")
    ref = _prepare(sim, cfg, "reference")
    ref_reps = _segment(ref, cfg)
    tk = next(iter(js.values()))["template_rep"] - 1
    s, _, e = ref_reps[tk]
    tpl = ref.elev[s:e + 1]
    x_tpl = np.linspace(0, 100, len(tpl))

    fig, axes = plt.subplots(2, 3, figsize=(FULL_W, 3.8), sharex=True, sharey=True)
    for ax, n in zip(axes.ravel(), names):
        att = _prepare(load_real(csv_dir / f"{n}.csv"), cfg, "attempt")
        partial = [r["partial"] for r in js[n]["attempt_reps"]]
        for (rs, _, re_), p in zip(_segment(att, cfg), partial):
            if p:
                continue
            y = att.elev[rs:re_ + 1]
            ax.plot(np.linspace(0, 100, len(y)), y, color=COLOR[n], lw=1, alpha=0.55)
        ax.plot(x_tpl, tpl, color=INK, lw=1.8, ls="--")
        ax.set_title(SESSIONS[n])
    axes[0, 0].text(52, tpl.max() + 4, "video template", fontsize=7.5, color=INK, ha="center")
    for ax in axes[1]:
        ax.set_xlabel("rep progress (%)")
    for ax in axes[:, 0]:
        ax.set_ylabel("elevation from rest (°)")
    axes[0, 0].set_xlim(0, 100)
    fig.tight_layout()
    save(fig, figs, "fig_rep_overlay")


def fig_sensitivity(sens: pd.DataFrame, names, figs):
    sweeps = [("compare_cutoff_hz", "comparison low-pass cutoff (Hz)", 2.0),
              ("min_rep_deg", "minimum rep size (°)", 20.0)]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.6), sharey=True)
    for ax, (sw, xlabel, default) in zip(axes, sweeps):
        d = sens[sens["sweep"] == sw]
        ax.axvline(default, color=INK2, ls=":", lw=1)
        ax.text(default, 101, "default", ha="center", va="bottom", fontsize=7.5, color=INK2)
        for n in names:
            dn = d[d["session"] == n].sort_values("value")
            ax.plot(dn["value"], dn["score"], color=COLOR[n], marker="o", ms=4,
                    markeredgecolor="white", markeredgewidth=0.6, label=SESSIONS[n])
        ax.set_xlabel(xlabel)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("session score")
    axes[0].legend(ncol=3, loc="upper center", bbox_to_anchor=(1.1, -0.25))
    save(fig, figs, "fig_sensitivity")


def fig_pose_still(js: dict, figs):
    """Rest and top-of-rep frames from the reference video's skeleton preview."""
    import cv2
    video = HERE / "poses" / "reference_good_form_preview.mp4"
    if not video.exists():
        print(f"  (no {video.name}, skipped pose still)", file=sys.stderr)
        return
    j = next(iter(js.values()))
    r = j["reference_reps"][j["template_rep"] - 1]
    # Rest = middle of the pause before the template rep (a rep's start_s is
    # already partway up, and the very start of the video is the subject getting into place).
    k = j["template_rep"] - 1
    prev_end = j["reference_reps"][k - 1]["end_s"] if k > 0 else max(0.0, r["start_s"] - 1.0)
    times = [("a  Rest between reps", (prev_end + r["start_s"]) / 2),
             ("b  Top of the template rep", r["start_s"] + r["up_s"] + r["hold_s"] / 2)]
    cap = cv2.VideoCapture(str(video))
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.0))
    for ax, (title, t) in zip(axes, times):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if ok:
            ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{title} (t = {t:.1f} s)")
        ax.axis("off")
    cap.release()
    fig.tight_layout()
    save(fig, figs, "fig_pose_frames")


# ---------------------------------------------------------------- tables
def to_markdown(t: pd.DataFrame) -> str:
    cells = [[str(c) for c in t.columns]] + [[str(v) for v in row] for row in t.to_numpy()]
    w = [max(len(r[k]) for r in cells) for k in range(len(cells[0]))]
    line = lambda r: "| " + " | ".join(c.ljust(w[k]) for k, c in enumerate(r)) + " |"
    return "\n".join([line(cells[0]), "|" + "|".join("-" * (x + 2) for x in w) + "|",
                      *map(line, cells[1:])]) + "\n"


def to_latex(t: pd.DataFrame, align: str) -> str:
    def esc(s):
        s = str(s)
        for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                     ("#", r"\#"), ("±", r"$\pm$"), ("°", r"$^\circ$"), ("σ", r"$\sigma$"),
                     ("τ", r"$\tau$"), ("²", r"$^2$"), ("|", r"$|$")):
            s = s.replace(a, b)
        return s
    rows = [" & ".join(esc(c) for c in t.columns) + r" \\", r"\midrule"]
    rows += [" & ".join(esc(v) for v in r) + r" \\" for r in t.to_numpy()]
    return "\\begin{tabular}{" + align + "}\n\\toprule\n" + "\n".join(rows) + \
        "\n\\bottomrule\n\\end{tabular}\n"


def write_tables(summary: pd.DataFrame, rest: pd.DataFrame | None, out: Path):
    s = summary[summary["ok"]].copy()
    tab = pd.DataFrame({
        "Session": s["label"],
        "Reps": s["reps"].astype(int),
        "Peak (°)": [f"{m:.1f} ± {sd:.1f}" for m, sd in zip(s["peak_deg"], s["peak_deg_sd"])],
        "Shape err. (°)": [f"{m:.1f} ± {sd:.1f}" for m, sd in zip(s["shape_err_deg"], s["shape_err_deg_sd"])],
        "Speed peaks": s["speed_peaks"].round(2),
        "Tempo ratio": s["tempo_ratio"].round(2),
        "Mount. resid. (°)": s["mounting_residual_deg"].round(1),
        "ROM": s["score_rom"].round(0).astype(int),
        "Shape": s["score_shape"].round(0).astype(int),
        "Smooth.": s["score_smoothness"].round(0).astype(int),
        "Tempo": s["score_tempo"].round(0).astype(int),
        "Score": s["score"].round(1),
        "Grade": s["grade"],
    })
    tab.to_csv(out / "table_sessions.csv", index=False)
    (out / "table_sessions.md").write_text(to_markdown(tab), encoding="utf-8")
    (out / "table_sessions.tex").write_text(
        to_latex(tab, "l" + "r" * (tab.shape[1] - 2) + "l"), encoding="utf-8")
    print("  table_sessions.csv/.md/.tex", file=sys.stderr)

    if rest is not None:
        # Pool the quiet windows of all sessions: mean of per-session SDs, spread of biases.
        rows = []
        for c in ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]:
            gyro = c.startswith("gyr")
            k = 1000.0 if gyro else 1.0  # gyro in mrad/s so the numbers read
            rows.append({"Channel": c, "Unit": "mrad/s" if gyro else "m/s²",
                         "Noise SD": f"{k * rest[f'{c}_sd'].mean():.3g}",
                         "Noise SD range": f"{k * rest[f'{c}_sd'].min():.3g}–{k * rest[f'{c}_sd'].max():.3g}",
                         "Rest mean (bias for gyro)": f"{k * rest[f'{c}_mean'].mean():.3g} ± "
                                                      f"{k * rest[f'{c}_mean'].std(ddof=1):.2g}"})
        t = pd.DataFrame(rows)
        t.to_csv(out / "table_rest_noise.csv", index=False)
        note = (f"\nQuietest {rest['window_s'].iloc[0]:.0f} s of each of {len(rest)} sessions at "
                f"{rest['rate_hz'].mean():.0f} Hz; max |gyr| within a window "
                f"{1000 * rest['gyr_norm_max'].max():.0f} mrad/s; mean |acc| at rest "
                f"{rest['acc_norm_mean'].mean():.3f} ± {rest['acc_norm_mean'].std(ddof=1):.3f} m/s² "
                f"(g = 9.807). The sensor was on the arm, so the noise SDs include body sway and are "
                f"upper bounds on sensor noise. Accelerometer rest means depend on how the arm hung, "
                f"so they are orientation, not bias.\n")
        (out / "table_rest_noise.md").write_text(to_markdown(t) + note, encoding="utf-8")
        (out / "table_rest_noise.tex").write_text(to_latex(t, "llrrr"), encoding="utf-8")
        print("  table_rest_noise.csv/.md/.tex", file=sys.stderr)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "report"), help="run_sessions.py output folder")
    ap.add_argument("--csv-dir", default=str(HERE / "Vids"))
    args = ap.parse_args(argv)
    out, csv_dir = Path(args.out), Path(args.csv_dir)
    figs = out / "figs"
    figs.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(out / "summary.csv")
    feats, scores, js = load_runs(out)
    names = [n for n in SESSIONS if n in js]
    rest_path = out / "rest_noise.csv"
    rest = pd.read_csv(rest_path) if rest_path.exists() else None

    fig_scores(scores, names, figs)
    fig_peak(feats, summary, names, figs)
    fig_features(feats, summary, names, figs)
    fig_overlay(js, out, csv_dir, names, figs)
    if (out / "sensitivity.csv").exists():
        fig_sensitivity(pd.read_csv(out / "sensitivity.csv"), names, figs)
    fig_pose_still(js, figs)
    write_tables(summary, rest, out)
    print(f"wrote figures to {figs}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
