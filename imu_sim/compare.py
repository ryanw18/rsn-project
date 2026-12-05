"""Step 3: compare the simulated ("correct form") IMU signal with a real recording.

1. Resample both signals to a common rate and band-limit the real IMU to the
   same cutoff as the video-derived one, so the comparison is fair.
2. Time sync: cross-correlate the rotation-invariant magnitudes |gyr| and
   |acc|, which do not depend on how the sensor is mounted.
3. Mounting: estimate the fixed rotation between the simulated segment axes
   and the real sensor axes (Kabsch / Wahba on gyroscope vectors), plus a
   constant gyroscope bias, then express the simulated signal in the real
   sensor frame.
4. Metrics on the synced overlap: per-axis RMSE, normalised RMSE and Pearson r.
5. Dynamic time warping (DTW) on all six channels, so tempo differences
   between the reference and the attempt are not counted as form errors.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from dtw import dtw as _dtw_python
from scipy.signal import correlate, correlation_lags
from scipy.spatial.transform import Rotation

from .virtual_imu import ACC, CHANNELS, GYR, lowpass


DTW_MAX_LEN = 2000  # samples per signal; longer inputs are decimated further


@dataclass
class CompareConfig:
    rate: float = 100.0              # common sample rate, Hz
    cutoff: float | None = 6.0       # low-pass for the real IMU (match the simulation)
    offset: float | None = None      # real_time = virtual_time + offset; None = estimate
    max_lag: float | None = None     # restrict the offset search, s
    align_axes: bool = True          # estimate sensor mounting rotation
    remove_gyro_bias: bool = True
    dtw_rate: float = 20.0           # DTW runs on signals downsampled to this rate
    dtw_band: float | None = 0.25    # Sakoe-Chiba band as a fraction of length (None = full)


@dataclass
class CompareResult:
    offset_s: float
    sync_correlation: float
    overlap_s: float
    mounting_rotation: list[list[float]]
    mounting_euler_xyz_deg: list[float]
    mounting_residual_rad_s: float
    gyro_bias_rad_s: list[float]
    per_channel: dict = field(default_factory=dict)
    magnitude: dict = field(default_factory=dict)
    dtw: dict = field(default_factory=dict)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))


def _info(msg: str) -> None:
    print(f"  compare: {msg}", file=sys.stderr)


def resample(df: pd.DataFrame, rate: float) -> tuple[np.ndarray, np.ndarray]:
    t = df["time"].to_numpy()
    t_new = np.arange(t[0], t[-1] + 1e-9, 1.0 / rate)
    x = np.column_stack([np.interp(t_new, t, df[c].to_numpy()) for c in CHANNELS])
    return t_new, x


def _z(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / (s if s > 1e-12 else 1.0)


def estimate_offset(tv, xv, tr, xr, rate, max_lag=None):
    """Offset (s) such that real_time = virtual_time + offset, plus the correlation curve."""
    sig_v = [_z(np.linalg.norm(xv[:, 3:], axis=1)), _z(np.linalg.norm(xv[:, :3], axis=1))]
    sig_r = [_z(np.linalg.norm(xr[:, 3:], axis=1)), _z(np.linalg.norm(xr[:, :3], axis=1))]
    lags = correlation_lags(len(xr), len(xv), mode="full")
    corr = np.zeros(len(lags))
    for w, a, b in zip((1.0, 0.5), sig_v, sig_r):
        # Divide by overlap length so short partial overlaps are not favoured or penalised.
        overlap = np.maximum(np.minimum(len(b), lags + len(a)) - np.maximum(0, lags), 1)
        corr += w * correlate(b, a, mode="full") / overlap
    corr /= 1.5
    offsets = tr[0] - tv[0] + lags / rate
    # Require at least half of the shorter signal to overlap.
    min_overlap = 0.5 * min(len(xv), len(xr))
    overlap = np.minimum(len(xr), lags + len(xv)) - np.maximum(0, lags)
    ok = overlap >= min_overlap
    if max_lag is not None:
        ok &= np.abs(offsets) <= max_lag
    if not ok.any():
        raise ValueError("No admissible time offset; check --max-lag or the recordings' lengths.")
    k = np.flatnonzero(ok)[np.argmax(corr[ok])]
    # Report the exact Pearson r of |gyr| on the chosen overlap.
    lag = lags[k]
    i0, i1 = max(0, -lag), min(len(xv), len(xr) - lag)
    r = np.corrcoef(sig_v[0][i0:i1], sig_r[0][i0 + lag:i1 + lag])[0, 1]
    return float(offsets[k]), float(r), offsets, corr


def estimate_mounting(gyr_virtual, gyr_real, remove_bias=True, iters=5):
    """Rotation M and bias b with gyr_real ~= M @ gyr_virtual + b."""
    bias = np.zeros(3)
    rot = Rotation.identity()
    for _ in range(iters if remove_bias else 1):
        rot, _ = Rotation.align_vectors(gyr_real - bias, gyr_virtual)
        if remove_bias:
            bias = (gyr_real - rot.apply(gyr_virtual)).mean(axis=0)
    resid = np.sqrt(np.mean(np.sum((rot.apply(gyr_virtual) + bias - gyr_real) ** 2, axis=1)))
    return rot, bias, float(resid)


def _metrics(v: np.ndarray, r: np.ndarray) -> dict:
    err = v - r
    rng = np.ptp(r) or 1.0
    with np.errstate(invalid="ignore"):
        corr = np.corrcoef(v, r)[0, 1] if v.std() > 1e-12 and r.std() > 1e-12 else float("nan")
    return {"rmse": float(np.sqrt(np.mean(err ** 2))),
            "nrmse": float(np.sqrt(np.mean(err ** 2)) / rng),
            "mae": float(np.mean(np.abs(err))),
            "pearson_r": float(corr)}


def dtw(a: np.ndarray, b: np.ndarray, band: float | None = None, step_pattern: str = "symmetric1"):
    """Multivariate DTW (Euclidean local distance) via the dtw-python package.

    band: Sakoe-Chiba window as a fraction of the longer length (None = no window).
    step_pattern: a dtw-python step pattern name; "symmetric1" adds each matched
    cell's distance once, so total cost / path length = mean distance along the path.
    Returns (total cost, path as a (k, 2) index array).
    """
    a = np.asarray(a, dtype=float).reshape(len(a), -1)
    b = np.asarray(b, dtype=float).reshape(len(b), -1)
    kw = {}
    if band is not None:
        # Diagonal-relative window, so it must at least cover the length difference.
        kw = {"window_type": "slantedband",
              "window_args": {"window_size": max(int(band * max(len(a), len(b))), abs(len(a) - len(b)) + 1)}}
    al = _dtw_python(a, b, dist_method="euclidean", step_pattern=step_pattern, **kw)
    return float(al.distance), np.column_stack([al.index1, al.index2])


def compare(virtual: pd.DataFrame, real: pd.DataFrame, cfg: CompareConfig | None = None,
            out_dir: str | Path | None = None) -> CompareResult:
    cfg = cfg or CompareConfig()
    fs = cfg.rate
    tv, xv = resample(virtual, fs)
    tr, xr = resample(real, fs)
    if cfg.cutoff:
        xr = lowpass(xr, fs, cfg.cutoff)
        xv = lowpass(xv, fs, cfg.cutoff)

    # ---- time sync ----
    if cfg.offset is None:
        offset, sync_r, lag_axis, lag_corr = estimate_offset(tv, xv, tr, xr, fs, cfg.max_lag)
        _info(f"estimated offset {offset:+.3f} s (magnitude correlation {sync_r:.2f})")
    else:
        offset, sync_r, lag_axis, lag_corr = cfg.offset, float("nan"), None, None

    # Real samples during the virtual span, and the virtual signal at those times.
    t_lo, t_hi = max(tr[0], tv[0] + offset), min(tr[-1], tv[-1] + offset)
    if t_hi - t_lo < 1.0:
        raise ValueError(f"Recordings overlap for only {max(t_hi - t_lo, 0):.2f} s after syncing.")
    sel = (tr >= t_lo) & (tr <= t_hi)
    t_common = tr[sel]
    xr_c = xr[sel]
    xv_c = np.column_stack([np.interp(t_common - offset, tv, xv[:, k]) for k in range(6)])

    # ---- sensor mounting ----
    if cfg.align_axes:
        rot, bias, resid = estimate_mounting(xv_c[:, 3:], xr_c[:, 3:], cfg.remove_gyro_bias)
    else:
        rot, bias = Rotation.identity(), np.zeros(3)
        if cfg.remove_gyro_bias:
            bias = (xr_c[:, 3:] - xv_c[:, 3:]).mean(axis=0)
        resid = float(np.sqrt(np.mean(np.sum((xv_c[:, 3:] + bias - xr_c[:, 3:]) ** 2, axis=1))))
    xv_s = np.hstack([rot.apply(xv_c[:, :3]), rot.apply(xv_c[:, 3:]) + bias])
    _info(f"mounting rotation (xyz Euler, deg) {np.round(rot.as_euler('xyz', degrees=True), 1)}, "
          f"gyro residual {resid:.3f} rad/s")

    per_channel = {c: _metrics(xv_s[:, k], xr_c[:, k]) for k, c in enumerate(CHANNELS)}
    magnitude = {
        "acc": _metrics(np.linalg.norm(xv_s[:, :3], axis=1), np.linalg.norm(xr_c[:, :3], axis=1)),
        "gyr": _metrics(np.linalg.norm(xv_s[:, 3:], axis=1), np.linalg.norm(xr_c[:, 3:], axis=1)),
    }

    # ---- DTW (tempo-invariant shape comparison) ----
    step = max(1, int(round(fs / cfg.dtw_rate)), int(np.ceil(len(xv_s) / DTW_MAX_LEN)))
    scale = xv_s.std(axis=0)
    scale[scale < 1e-9] = 1.0
    a = (xv_s[::step] - xv_s.mean(0)) / scale
    b = (xr_c[::step] - xv_s.mean(0)) / scale
    dtw_cost, path = dtw(a, b, cfg.dtw_band)
    warped_v, warped_r = xv_s[::step][path[:, 0]], xr_c[::step][path[:, 1]]
    dtw_info = {
        "normalised_cost": dtw_cost / len(path),
        "path_length": int(len(path)),
        "per_channel_after_warp": {c: _metrics(warped_v[:, k], warped_r[:, k])
                                   for k, c in enumerate(CHANNELS)},
    }
    dtw_info["mean_pearson_r_after_warp"] = float(np.nanmean(
        [m["pearson_r"] for m in dtw_info["per_channel_after_warp"].values()]))

    result = CompareResult(
        offset_s=offset, sync_correlation=sync_r, overlap_s=float(t_hi - t_lo),
        mounting_rotation=rot.as_matrix().tolist(),
        mounting_euler_xyz_deg=rot.as_euler("xyz", degrees=True).tolist(),
        mounting_residual_rad_s=resid, gyro_bias_rad_s=bias.tolist(),
        per_channel=per_channel, magnitude=magnitude, dtw=dtw_info,
    )

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        result.to_json(out / "metrics.json")
        aligned = pd.DataFrame({"time": t_common,
                                **{f"sim_{c}": xv_s[:, k] for k, c in enumerate(CHANNELS)},
                                **{f"real_{c}": xr_c[:, k] for k, c in enumerate(CHANNELS)}})
        aligned.to_csv(out / "aligned.csv", index=False)
        from .plots import plot_comparison
        plot_comparison(out, t_common, xv_s, xr_c, lag_axis, lag_corr, offset,
                        a, b, path, step / fs)
        _info(f"wrote metrics.json, aligned.csv and plots to {out}")
    return result


def summary_table(res: CompareResult) -> str:
    lines = [f"offset {res.offset_s:+.3f} s | overlap {res.overlap_s:.1f} s | "
             f"sync r {res.sync_correlation:.2f} | mounting residual "
             f"{res.mounting_residual_rad_s:.3f} rad/s",
             f"{'channel':<9}{'RMSE':>8} {'unit':<6}{'NRMSE':>7}{'r':>7}{'r (DTW)':>9}"]
    warped = res.dtw["per_channel_after_warp"]
    for c in CHANNELS:
        m, u = res.per_channel[c], "m/s2" if c in ACC else "rad/s"
        lines.append(f"{c:<9}{m['rmse']:>8.3f} {u:<6}{m['nrmse']:>7.2f}"
                     f"{m['pearson_r']:>7.2f}{warped[c]['pearson_r']:>9.2f}")
    lines.append(f"DTW normalised cost {res.dtw['normalised_cost']:.3f}, mean r after warp "
                 f"{res.dtw['mean_pearson_r_after_warp']:.2f}")
    return "\n".join(lines)


__all__ = ["CompareConfig", "CompareResult", "compare", "summary_table", "ACC", "GYR"]
