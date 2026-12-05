"""Rep-by-rep comparison that does not depend on tempo or on recording at the same time.

Use this when the reference (video) and the attempt (real IMU) were recorded
separately: different tempo, number of reps and pauses. ``compare.compare``
assumes one fixed time offset and fails in that case.

1. Elevation. For each recording, the "up" direction in the sensor frame
   (simulated: from the segment orientation; real: low-passed accelerometer)
   is compared with "up" at rest, at the start of the recording. The angle
   between them is how far the segment has moved from its starting pose
   relative to gravity, e.g. the arm elevation in a lateral raise. It does not
   depend on how the sensor is mounted, so no time sync or axis alignment is
   needed yet.
2. Reps are segmented from the peaks of that angle.
3. The most typical reference rep (smallest total DTW distance to the other
   reference reps) becomes the template.
4. Each attempt rep is time-normalised (0-100 % of the rep) and then aligned
   to the template with DTW (dtw-python, slope-constrained step pattern), which
   removes tempo differences without letting the warp hide changes in shape.
5. The sensor mounting is estimated from the warped pairs (Wahba on the "up"
   vectors and gyro directions), and the simulated signals are rotated into
   the real sensor's axes for per-channel metrics.
6. Per-rep form features are compared with the template: peak elevation,
   duration, up / hold / down times, peak angular speed and smoothness (the
   number of speed peaks per rep; 2 = one smooth raise and one smooth lower).
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation

from .compare import _metrics, dtw, resample
from .virtual_imu import CHANNELS, G, lowpass

QUAT = ["qx", "qy", "qz", "qw"]
FEATURES = [  # key, label, unit
    ("peak_deg", "peak elevation", "deg"),
    ("duration_s", "rep duration", "s"),
    ("up_s", "raise time", "s"),
    ("hold_s", "hold at top", "s"),
    ("down_s", "lower time", "s"),
    ("peak_speed_dps", "peak angular speed", "deg/s"),
    ("speed_peaks", "speed peaks / rep", ""),
]


@dataclass
class RepConfig:
    rate: float = 100.0            # analysis sample rate, Hz
    cutoff: float = 2.0            # low-pass for both signals, Hz (rep motion is slow)
    gravity: tuple[float, float, float] = (0.0, G, 0.0)  # MediaPipe world, as in SimConfig
    min_rep_deg: float = 20.0      # a rep must move at least this far from rest
    min_rep_s: float = 1.0         # minimum time between rep peaks
    partial_frac: float = 0.6      # reps below this fraction of the median peak are "partial"
    dtw_points: int = 100          # each rep is resampled to this many points before DTW
    dtw_step_pattern: str = "symmetricP1"  # dtw-python step pattern (slope limited to 1/2..2)
    align_axes: bool = True        # estimate the sensor mounting rotation


@dataclass
class RepCompareResult:
    reference_reps: list[dict]
    attempt_reps: list[dict]
    template_rep: int
    summary: dict
    mounting_rotation: list[list[float]]
    mounting_euler_xyz_deg: list[float]
    mounting_residual_deg: float
    per_channel: dict = field(default_factory=dict)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))


def _info(msg: str) -> None:
    print(f"  reps: {msg}", file=sys.stderr)


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 1e-12, n, 1.0)


@dataclass
class _Track:
    """One recording prepared for rep analysis (all arrays on a common time grid)."""
    name: str
    t: np.ndarray
    x: np.ndarray     # (n, 6) low-passed acc + gyr, sensor frame
    up: np.ndarray    # (n, 3) unit "up" direction in the sensor frame
    elev: np.ndarray  # (n,) angle from the rest pose, deg
    rest_t: float


def _prepare(df: pd.DataFrame, cfg: RepConfig, name: str) -> _Track:
    t, x = resample(df, cfg.rate)
    x = lowpass(x, cfg.rate, cfg.cutoff)
    if all(c in df for c in QUAT):
        # Simulated signal: exact "up" from the segment orientation, free of
        # the linear-acceleration noise that differentiating landmarks adds.
        g = np.asarray(cfg.gravity, dtype=float)
        up_raw = Rotation.from_quat(df[QUAT].to_numpy()).inv().apply(-g / np.linalg.norm(g))
        up = np.column_stack([np.interp(t, df["time"], up_raw[:, k]) for k in range(3)])
        up = _unit(lowpass(up, cfg.rate, cfg.cutoff))
    else:
        up = _unit(x[:, :3])  # accelerometer at low frequency ~ specific force of gravity = up

    # Rest pose: the earliest quiet half-second (recordings should start at rest).
    win = max(1, int(round(0.5 * cfg.rate)))
    gmag = np.convolve(np.linalg.norm(x[:, 3:], axis=1), np.ones(win) / win, mode="valid")
    i0 = int(np.flatnonzero(gmag <= np.percentile(gmag, 20))[0])
    up_rest = _unit(up[i0:i0 + win].mean(axis=0))
    elev = np.degrees(np.arccos(np.clip(up @ up_rest, -1.0, 1.0)))
    return _Track(name, t, x, up, elev, float(t[i0]))


def _segment(tr: _Track, cfg: RepConfig) -> list[tuple[int, int, int]]:
    """(start, peak, end) indices of each rep."""
    e = tr.elev
    span = np.percentile(e, 99) - np.percentile(e, 1)
    prom = max(cfg.min_rep_deg, 0.3 * span)
    peaks, _ = find_peaks(e, prominence=prom, distance=max(1, int(cfg.min_rep_s * cfg.rate)))
    base = np.percentile(e, 5)
    reps = []
    for k, p in enumerate(peaks):
        thr = base + 0.15 * (e[p] - base)
        lo = peaks[k - 1] if k > 0 else 0
        hi = peaks[k + 1] if k + 1 < len(peaks) else len(e) - 1
        before = np.flatnonzero(e[lo:p] <= thr)
        start = lo + (before[-1] if before.size else int(np.argmin(e[lo:p])))
        after = np.flatnonzero(e[p:hi + 1] <= thr)
        end = p + (after[0] if after.size else int(np.argmin(e[p:hi + 1])))
        if end - start >= 3:
            reps.append((start, p, end))
    return reps


def _features(tr: _Track, rep: tuple[int, int, int], cfg: RepConfig) -> dict:
    s, p, e_ = rep
    e = tr.elev[s:e_ + 1]
    t = tr.t[s:e_ + 1]
    lo, pk = e[0], tr.elev[p]
    top = np.flatnonzero(e >= lo + 0.9 * (pk - lo))
    speed = np.abs(np.gradient(e, t))
    # Pad with zeros so a speed maximum right at the rep boundary still counts as a peak.
    padded = np.concatenate([[0.0], speed, [0.0]])
    sp_peaks, _ = find_peaks(padded, prominence=0.25 * speed.max()) if speed.max() > 0 else ([], None)
    return {
        "start_s": float(t[0]), "end_s": float(t[-1]),
        "peak_deg": float(pk),
        "duration_s": float(t[-1] - t[0]),
        "up_s": float(t[top[0]] - t[0]),
        "hold_s": float(t[top[-1]] - t[top[0]]),
        "down_s": float(t[-1] - t[top[-1]]),
        "peak_speed_dps": float(speed.max()),
        "speed_peaks": int(len(sp_peaks)),
    }


def _rep_dtw(a: np.ndarray, b: np.ndarray, cfg: RepConfig):
    """Align two rep elevation curves.

    Overall tempo is removed first by resampling each rep to ``cfg.dtw_points``
    samples of rep progress (tempo is reported separately as the duration
    ratio). DTW then only absorbs timing differences *within* the rep, and the
    slope-constrained step pattern (symmetricP1: local stretch between 1/2 and 2)
    stops it from hiding real differences, e.g. a much longer hold, by
    collapsing one curve onto a single point.

    Returns (mean |difference| along the path in deg, path as indices into a and b).
    """
    n = cfg.dtw_points
    pa, pb = np.linspace(0, len(a) - 1, n), np.linspace(0, len(b) - 1, n)
    ra, rb = np.interp(pa, np.arange(len(a)), a), np.interp(pb, np.arange(len(b)), b)
    _, path = dtw(ra, rb, step_pattern=cfg.dtw_step_pattern)
    err = float(np.mean(np.abs(ra[path[:, 0]] - rb[path[:, 1]])))
    return err, np.column_stack([np.rint(pa[path[:, 0]]), np.rint(pb[path[:, 1]])]).astype(int)


def _mark_partial(feats: list[dict], cfg: RepConfig) -> None:
    if not feats:
        return
    med = np.median([f["peak_deg"] for f in feats])
    for f in feats:
        f["partial"] = bool(f["peak_deg"] < cfg.partial_frac * med)


def _stats(vals: list[float]) -> dict:
    v = np.asarray(vals, dtype=float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0} if len(v) else \
        {"mean": float("nan"), "sd": float("nan")}


def compare_reps(reference: pd.DataFrame, attempt: pd.DataFrame, cfg: RepConfig | None = None,
                 out_dir: str | Path | None = None) -> RepCompareResult:
    """Compare the reps of ``attempt`` (real IMU) with the reps of ``reference`` (simulated)."""
    cfg = cfg or RepConfig()
    ref, att = _prepare(reference, cfg, "reference"), _prepare(attempt, cfg, "attempt")
    ref_reps, att_reps = _segment(ref, cfg), _segment(att, cfg)
    if not ref_reps:
        raise ValueError("No reps found in the reference (video); is the motion large enough?")
    if not att_reps:
        raise ValueError("No reps found in the real IMU recording; is the motion large enough?")
    ref_f = [_features(ref, r, cfg) for r in ref_reps]
    att_f = [_features(att, r, cfg) for r in att_reps]
    _mark_partial(ref_f, cfg)
    _mark_partial(att_f, cfg)
    _info(f"reference: {len(ref_reps)} reps (rest pose at {ref.rest_t:.1f} s); "
          f"attempt: {len(att_reps)} reps (rest pose at {att.rest_t:.1f} s)")

    # ---- template: the medoid of the full reference reps ----
    full = [k for k, f in enumerate(ref_f) if not f["partial"]] or list(range(len(ref_f)))
    curves = [ref.elev[s:e + 1] for s, _, e in ref_reps]
    if len(full) > 1:
        dist = np.zeros((len(full), len(full)))
        for i in range(len(full)):
            for j in range(i + 1, len(full)):
                dist[i, j] = dist[j, i] = _rep_dtw(curves[full[i]], curves[full[j]], cfg)[0]
        tk = full[int(np.argmin(dist.sum(axis=1)))]
    else:
        tk = full[0]
    t_s, _, t_e = ref_reps[tk]
    template = ref.elev[t_s:t_e + 1]
    _info(f"template = reference rep {tk + 1}")

    # ---- warp every attempt rep onto the template ----
    pairs_ref, pairs_att = [], []
    for f, (s, _, e) in zip(att_f, att_reps):
        shape, path = _rep_dtw(template, att.elev[s:e + 1], cfg)
        f["shape_err_deg"] = float(shape)
        f["tempo_ratio"] = f["duration_s"] / ref_f[tk]["duration_s"]
        if not f["partial"]:
            pairs_ref.append(t_s + path[:, 0])
            pairs_att.append(s + path[:, 1])
    if not pairs_ref:
        raise ValueError("Every attempt rep is partial; nothing to compare.")
    ir, ia = np.concatenate(pairs_ref), np.concatenate(pairs_att)

    # ---- sensor mounting from warped pairs ----
    sim_x, real_x = ref.x[ir], att.x[ia]
    if cfg.align_axes:
        gs, gr = sim_x[:, 3:], real_x[:, 3:]
        ns, nr = np.linalg.norm(gs, axis=1), np.linalg.norm(gr, axis=1)
        moving = (ns > 0.2 * ns.max()) & (nr > 0.2 * nr.max())
        # Gyro magnitudes scale with tempo, so only their directions are used.
        a = np.vstack([att.up[ia], _unit(gr[moving])])
        b = np.vstack([ref.up[ir], _unit(gs[moving])])
        w = np.concatenate([np.ones(len(ia)), 0.5 * np.ones(moving.sum())])
        rot, _ = Rotation.align_vectors(a, b, weights=w)
    else:
        rot = Rotation.identity()
    resid = float(np.degrees(np.mean(np.arccos(np.clip(
        np.sum(rot.apply(ref.up[ir]) * att.up[ia], axis=1), -1, 1)))))
    _info(f"mounting rotation (xyz Euler, deg) {np.round(rot.as_euler('xyz', degrees=True), 1)}, "
          f"mean 'up' mismatch after warping {resid:.1f} deg")
    sim_s = np.hstack([rot.apply(sim_x[:, :3]), rot.apply(sim_x[:, 3:])])
    per_channel = {c: _metrics(sim_s[:, k], real_x[:, k]) for k, c in enumerate(CHANNELS)}

    # ---- summary ----
    good = [f for f in att_f if not f["partial"]]
    ref_good = [ref_f[k] for k in full]
    summary = {"reference_reps": len(ref_f), "reference_partial": len(ref_f) - len(full),
               "attempt_reps": len(att_f), "attempt_partial": len(att_f) - len(good)}
    for key, _, _ in FEATURES:
        summary[key] = {"template": ref_f[tk][key],
                        "reference": _stats([f[key] for f in ref_good]),
                        "attempt": _stats([f[key] for f in good])}
        summary[key]["diff_vs_template"] = summary[key]["attempt"]["mean"] - ref_f[tk][key]
    summary["shape_err_deg"] = _stats([f["shape_err_deg"] for f in good])
    summary["tempo_ratio"] = _stats([f["tempo_ratio"] for f in good])

    result = RepCompareResult(
        reference_reps=ref_f, attempt_reps=att_f, template_rep=tk + 1, summary=summary,
        mounting_rotation=rot.as_matrix().tolist(),
        mounting_euler_xyz_deg=rot.as_euler("xyz", degrees=True).tolist(),
        mounting_residual_deg=resid, per_channel=per_channel)

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        result.to_json(out / "reps.json")
        rows = [{"recording": "reference (video)", "rep": i + 1, "template": i == tk, **f}
                for i, f in enumerate(ref_f)]
        rows += [{"recording": "attempt (IMU)", "rep": i + 1, "template": False, **f}
                 for i, f in enumerate(att_f)]
        pd.DataFrame(rows).to_csv(out / "reps.csv", index=False)
        from .plots import plot_reps
        plot_reps(out, ref, att, ref_reps, att_reps, ref_f, att_f, tk, ir, ia, sim_s, real_x)
        _info(f"wrote reps.json, reps.csv and plots to {out}")
    return result


def reps_table(res: RepCompareResult) -> str:
    s = res.summary
    lines = [
        f"reference (video): {s['reference_reps']} reps ({s['reference_partial']} partial), "
        f"template = rep {res.template_rep}",
        f"attempt (IMU):     {s['attempt_reps']} reps ({s['attempt_partial']} partial)",
        "",
        f"{'':<28}{'template':>9}{'reference (mean +/- sd)':>24}{'attempt (mean +/- sd)':>24}"
        f"{'diff':>9}",
    ]

    def ms(d: dict, fmt: str = ".1f") -> str:
        return f"{format(d['mean'], fmt):>9} +/- {format(d['sd'], fmt):<6}"

    for key, label, unit in FEATURES:
        v = s[key]
        name = f"{label}{f' [{unit}]' if unit else ''}"
        lines.append(f"{name:<28}{v['template']:>9.1f}{ms(v['reference']):>24}{ms(v['attempt']):>24}"
                     f"{v['diff_vs_template']:>+9.1f}")
    lines += [
        f"{'tempo (attempt / template)':<28}{'':>33}{ms(s['tempo_ratio'], '.2f'):>24}",
        f"{'shape error after DTW [deg]':<28}{'':>33}{ms(s['shape_err_deg']):>24}",
        "",
        f"mounting residual {res.mounting_residual_deg:.1f} deg; per-channel after warping + mounting:",
        f"{'channel':<9}{'RMSE':>8} {'unit':<6}{'r':>7}",
    ]
    for c, m in res.per_channel.items():
        lines.append(f"{c:<9}{m['rmse']:>8.3f} {'m/s2' if c.startswith('acc') else 'rad/s':<6}"
                     f"{m['pearson_r']:>7.2f}")
    return "\n".join(lines)


__all__ = ["RepConfig", "RepCompareResult", "compare_reps", "reps_table"]
