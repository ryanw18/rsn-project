"""Rep segmentation and time normalisation for lateral-raise elevation traces.

Pure numpy/scipy, no ROS or VQF dependency, so it can be tested on synthetic data.
"""
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt


@dataclass
class SegmentConfig:
    fs: float = 50.0              # Hz, uniform rate after resampling
    lowpass_hz: float = 3.0       # zero-phase smoothing before peak finding
    min_peak_deg: float = 40.0    # a rep must reach at least this elevation
    min_prominence_deg: float = 30.0
    min_gap_s: float = 0.8        # minimum time between peaks
    min_rep_s: float = 1.0
    max_rep_s: float = 12.0
    trim_deg: float = 3.0         # trim bottom dwell to within this of the rep's minimum
    plane_valid_deg: float = 20.0  # plane angle is only meaningful above this elevation
    n_phase: int = 100            # points per phase-normalised rep (even)


def resample_uniform(t, x, fs):
    """Linear resample onto a uniform grid starting at t[0]."""
    t_u = np.arange(t[0], t[-1], 1.0 / fs)
    return t_u, np.interp(t_u, t, x)


def fill_plane(t, elev, plane_deg, fs, valid_deg=20.0):
    """Resample plane angle to the uniform grid and fill the NaN gaps.

    kinematics.calculate_plane_drift returns NaN when the arm is below ~20 deg.
    Gaps are linearly bridged (ends held) so downstream code gets a continuous
    signal; `mask` tells you where the value is real.
    Returns t_u, elev_u, plane_u, mask_u.
    """
    t_u, elev_u = resample_uniform(t, elev, fs)
    ok = ~np.isnan(plane_deg)
    if ok.sum() < 2:
        return t_u, elev_u, np.zeros_like(t_u), np.zeros_like(t_u, dtype=bool)
    rad = np.unwrap(np.radians(plane_deg[ok]))
    plane_u = np.degrees(np.interp(t_u, t[ok], rad))
    return t_u, elev_u, plane_u, elev_u >= valid_deg


def lowpass(x, fs, fc):
    sos = butter(4, fc, btype="low", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def segment_reps(elev_s, cfg: SegmentConfig):
    """Find reps in a smoothed elevation trace.

    Returns a list of (i_start, i_peak, i_end) sample indices.
    Boundaries sit at the local minimum between neighbouring peaks, then the
    dwell at the bottom is trimmed so a rep starts when the arm starts to rise.
    """
    fs = cfg.fs
    peaks, _ = find_peaks(
        elev_s,
        height=cfg.min_peak_deg,
        prominence=cfg.min_prominence_deg,
        distance=max(1, int(cfg.min_gap_s * fs)),
    )
    n = len(elev_s)
    reps = []
    for k, p in enumerate(peaks):
        prev = peaks[k - 1] if k > 0 else 0
        nxt = peaks[k + 1] if k < len(peaks) - 1 else n - 1

        iml = prev + int(np.argmin(elev_s[prev:p + 1]))
        imr = p + int(np.argmin(elev_s[p:nxt + 1]))

        seg_l = np.where(elev_s[iml:p + 1] <= elev_s[iml] + cfg.trim_deg)[0]
        seg_r = np.where(elev_s[p:imr + 1] <= elev_s[imr] + cfg.trim_deg)[0]
        i0 = iml + int(seg_l[-1])
        i1 = p + int(seg_r[0])

        dur = (i1 - i0) / fs
        if cfg.min_rep_s <= dur <= cfg.max_rep_s:
            reps.append((i0, int(p), i1))
    return reps


def rep_to_phase(x, i0, ip, i1, n=100):
    """Time-normalise one rep to n points with the peak pinned at phase 0.5.

    Aligning the peak keeps the mean trace sharp when reps have different
    up/down time ratios.
    """
    h = n // 2
    up = np.interp(np.linspace(i0, ip, h, endpoint=False), np.arange(len(x)), x)
    dn = np.interp(np.linspace(ip, i1, n - h), np.arange(len(x)), x)
    return np.concatenate([up, dn])


def rep_features(elev_s, plane_u, mask_u, i0, ip, i1, fs):
    """Scalar descriptors used for filtering/inspection (not for training)."""
    raised = mask_u[i0:i1 + 1]
    pl = plane_u[i0:i1 + 1][raised]
    return {
        "duration_s": (i1 - i0) / fs,
        "t_up_s": (ip - i0) / fs,
        "t_down_s": (i1 - ip) / fs,
        "peak_deg": float(elev_s[ip]),
        "start_deg": float(elev_s[i0]),
        "end_deg": float(elev_s[i1]),
        "rom_deg": float(elev_s[ip] - 0.5 * (elev_s[i0] + elev_s[i1])),
        "plane_mean_deg": float(pl.mean()) if pl.size else float("nan"),
        "plane_absmax_deg": float(np.abs(pl).max()) if pl.size else float("nan"),
    }


def process_signals(t, elev, plane_deg, cfg: SegmentConfig = SegmentConfig()):
    """Full signal -> reps. Returns dict with uniform traces and a list of reps.

    Each rep dict has: i0, ip, i1, features, phase_elev, phase_plane, elev_t, plane_t
    (the *_t arrays are the un-normalised, real-time traces at cfg.fs).
    """
    t_u, elev_u, plane_u, mask_u = fill_plane(t, elev, plane_deg, cfg.fs, cfg.plane_valid_deg)
    elev_s = lowpass(elev_u, cfg.fs, cfg.lowpass_hz)
    plane_s = lowpass(plane_u, cfg.fs, cfg.lowpass_hz)

    # np.unwrap in fill_plane can leave a persistent multiple-of-360 offset after one
    # excursion past +-180 deg. Re-centre each rep on its own median (never mid-rep).
    plane_s = plane_s.copy()
    bounds = segment_reps(elev_s, cfg)
    for i0, ip, i1 in bounds:
        seg_m = mask_u[i0:i1 + 1]
        ref = np.median(plane_s[i0:i1 + 1][seg_m]) if seg_m.any() else np.median(plane_s[i0:i1 + 1])
        plane_s[i0:i1 + 1] -= 360.0 * np.round(ref / 360.0)

    reps = []
    for i0, ip, i1 in bounds:
        reps.append({
            "i0": i0, "ip": ip, "i1": i1,
            "features": rep_features(elev_s, plane_s, mask_u, i0, ip, i1, cfg.fs),
            "phase_elev": rep_to_phase(elev_s, i0, ip, i1, cfg.n_phase),
            "phase_plane": rep_to_phase(plane_s, i0, ip, i1, cfg.n_phase),
            "elev_t": elev_s[i0:i1 + 1].copy(),
            "plane_t": plane_s[i0:i1 + 1].copy(),
        })
    return {"t": t_u, "elev": elev_s, "plane": plane_s, "mask": mask_u, "reps": reps}
