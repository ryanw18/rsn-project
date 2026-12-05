"""Comparison figures (written as PNGs)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SIM = dict(color="#1f77b4", lw=1.4, label="simulated (video)")
REAL = dict(color="#d62728", lw=1.0, alpha=0.85, label="real IMU")


def plot_simulated(df, path: str | Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for ax, prefix, unit in ((axes[0], "acc", "m/s²"), (axes[1], "gyr", "rad/s")):
        for c, col in zip("xyz", ("#1f77b4", "#ff7f0e", "#2ca02c")):
            ax.plot(df["time"], df[f"{prefix}_{c}"], color=col, lw=1.2, label=c)
        ax.set_ylabel(f"{prefix} [{unit}]")
        ax.legend(loc="upper right", ncol=3, frameon=False)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("video time [s]")
    fig.suptitle("Simulated IMU (segment axes)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_comparison(out: Path, t, sim, real, lag_axis, lag_corr, offset,
                    dtw_a, dtw_b, path, dtw_dt) -> None:
    # 1. Per-axis overlay in the real sensor frame.
    fig, axes = plt.subplots(3, 2, figsize=(13, 8), sharex=True)
    for k in range(6):
        ax = axes[k % 3, k // 3]
        ax.plot(t, real[:, k], **REAL)
        ax.plot(t, sim[:, k], **SIM)
        name = ("acc", "gyr")[k // 3] + "_" + "xyz"[k % 3]
        ax.set_ylabel(f"{name} [{'m/s²' if k < 3 else 'rad/s'}]")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(loc="upper right", frameon=False)
    for ax in axes[-1]:
        ax.set_xlabel("IMU time [s]")
    fig.suptitle("Simulated vs real IMU (synced, simulated rotated into sensor frame)")
    fig.tight_layout()
    fig.savefig(out / "signals.png", dpi=130)
    plt.close(fig)

    # 2. Magnitudes and the time-sync correlation curve.
    n = 3 if lag_axis is not None else 2
    fig, axes = plt.subplots(n, 1, figsize=(11, 2.6 * n))
    for ax, sl, label in ((axes[0], slice(0, 3), "|acc| [m/s²]"), (axes[1], slice(3, 6), "|gyr| [rad/s]")):
        ax.plot(t, np.linalg.norm(real[:, sl], axis=1), **REAL)
        ax.plot(t, np.linalg.norm(sim[:, sl], axis=1), **SIM)
        ax.set_ylabel(label)
        ax.set_xlabel("IMU time [s]")
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper right", frameon=False)
    if lag_axis is not None:
        axes[2].plot(lag_axis, lag_corr, color="0.3", lw=1)
        axes[2].axvline(offset, color="#d62728", ls="--", label=f"offset {offset:+.2f} s")
        axes[2].set_xlabel("candidate offset [s]  (real time = video time + offset)")
        axes[2].set_ylabel("correlation")
        axes[2].legend(frameon=False)
        axes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "magnitude_sync.png", dpi=130)
    plt.close(fig)

    # 3. DTW: warping path and warped magnitudes.
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.6]})
    ax0.plot(path[:, 1] * dtw_dt, path[:, 0] * dtw_dt, color="k", lw=1.2)
    lim = max(len(dtw_a), len(dtw_b)) * dtw_dt
    ax0.plot([0, lim], [0, lim], color="0.7", ls=":", lw=1, label="same tempo")
    ax0.set_xlabel("real [s]")
    ax0.set_ylabel("simulated [s]")
    ax0.set_title("DTW warping path")
    ax0.legend(frameon=False)
    ax0.grid(alpha=0.3)
    idx = np.arange(len(path)) * dtw_dt
    ax1.plot(idx, np.linalg.norm(dtw_b[path[:, 1], 3:], axis=1), **REAL)
    ax1.plot(idx, np.linalg.norm(dtw_a[path[:, 0], 3:], axis=1), **SIM)
    ax1.set_xlabel("warped time [s]")
    ax1.set_ylabel("|gyr| (normalised)")
    ax1.set_title("After time warping")
    ax1.legend(frameon=False)
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "dtw.png", dpi=130)
    plt.close(fig)


def plot_reps(out: Path, ref, att, ref_reps, att_reps, ref_f, att_f, tk, ir, ia, sim_s, real_x) -> None:
    """Figures for the rep-by-rep comparison (see reps.py)."""
    # 1. Elevation over time with the detected reps.
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.5))
    for ax, tr, reps, feats, style, title in (
            (axes[0], ref, ref_reps, ref_f, SIM, "reference (video)"),
            (axes[1], att, att_reps, att_f, REAL, "attempt (real IMU)")):
        ax.plot(tr.t, tr.elev, color=style["color"], lw=1.2)
        for k, ((s, p, e), f) in enumerate(zip(reps, feats)):
            colour = "0.85" if f["partial"] else ("#ffe08a" if (tr is ref and k == tk) else "#e8eef7")
            ax.axvspan(tr.t[s], tr.t[e], color=colour, zorder=0)
            ax.annotate(f"{k + 1}", (tr.t[p], tr.elev[p]), textcoords="offset points",
                        xytext=(0, 4), ha="center", fontsize=8)
        ax.axvline(tr.rest_t, color="0.4", ls=":", lw=1)
        ax.set_ylabel("elevation from rest [deg]")
        ax.set_title(f"{title}: reps shaded (template yellow, partial grey); dotted = rest pose")
        ax.grid(alpha=0.3)
    axes[1].set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(out / "reps_timeline.png", dpi=130)
    plt.close(fig)

    # 2. Every rep on a 0-100 % time axis, so tempo is factored out visually.
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 4.8))
    pct = np.linspace(0, 100, 201)

    def norm_curve(tr, s, e):
        return np.interp(pct, np.linspace(0, 100, e - s + 1), tr.elev[s:e + 1])

    att_curves = [norm_curve(att, s, e) for (s, _, e), f in zip(att_reps, att_f) if not f["partial"]]
    for c in att_curves:
        ax0.plot(pct, c, color=REAL["color"], lw=0.7, alpha=0.35)
    if att_curves:
        ax0.plot(pct, np.mean(att_curves, axis=0), color=REAL["color"], lw=2, label="attempt mean")
    s, _, e = ref_reps[tk]
    ax0.plot(pct, norm_curve(ref, s, e), color=SIM["color"], lw=2.2, label="template (video)")
    ax0.set_xlabel("rep progress [%]")
    ax0.set_ylabel("elevation from rest [deg]")
    ax0.set_title("Rep shape (time-normalised)")
    ax0.legend(frameon=False)
    ax0.grid(alpha=0.3)
    # Real time axis, to show tempo.
    ax1.plot(ref.t[s:e + 1] - ref.t[s], ref.elev[s:e + 1], color=SIM["color"], lw=2.2, label="template (video)")
    for (s2, _, e2), f in zip(att_reps, att_f):
        if not f["partial"]:
            ax1.plot(att.t[s2:e2 + 1] - att.t[s2], att.elev[s2:e2 + 1], color=REAL["color"], lw=0.8, alpha=0.4)
    ax1.plot([], [], color=REAL["color"], lw=0.8, label="attempt reps")
    ax1.set_xlabel("time from rep start [s]")
    ax1.set_title("Rep tempo")
    ax1.legend(frameon=False)
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "reps_overlay.png", dpi=130)
    plt.close(fig)

    # 3. Channels after time warping + mounting rotation, all attempt reps back to back.
    fig, axes = plt.subplots(3, 2, figsize=(13, 8), sharex=True)
    idx = np.arange(len(ir))
    for k in range(6):
        ax = axes[k % 3, k // 3]
        ax.plot(idx, real_x[:, k], **REAL)
        ax.plot(idx, sim_s[:, k], **SIM)
        name = ("acc", "gyr")[k // 3] + "_" + "xyz"[k % 3]
        ax.set_ylabel(f"{name} [{'m/s²' if k < 3 else 'rad/s'}]")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(loc="upper right", frameon=False)
    for ax in axes[-1]:
        ax.set_xlabel("warped sample (attempt reps back to back)")
    fig.suptitle("Template rep warped onto each attempt rep, rotated into the IMU's axes")
    fig.tight_layout()
    fig.savefig(out / "reps_channels.png", dpi=130)
    plt.close(fig)
