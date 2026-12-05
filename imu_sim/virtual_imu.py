"""Step 2: landmarks -> simulated accelerometer + gyroscope for one body segment.

Physics
-------
Let R(t) rotate sensor-frame vectors into the world frame, p(t) be the sensor
position in the world and g the gravity vector in the world frame.

* Accelerometer (specific force, what a real MEMS accelerometer reports):
      f_s = R^T (p'' - g)          -> reads about +9.81 m/s^2 "up" at rest
* Gyroscope (body-frame angular velocity):
      [w_s]x = R^T R'              -> from  R_{k-1}^T R_{k+1} = exp(2 dt [w_s]x)

Pose landmarks are noisy and differentiating twice amplifies noise, so the
landmark trajectories are low-pass filtered (zero-phase Butterworth) first.
Positions are then fitted with a cubic spline and orientations with a
rotation spline, which also resamples to the requested output rate.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation, RotationSpline

from .pose import PoseSequence
from .skeleton import LANDMARKS, Placement, get_placement, landmark_indices

G = 9.80665
ACC = ["acc_x", "acc_y", "acc_z"]
GYR = ["gyr_x", "gyr_y", "gyr_z"]
CHANNELS = ACC + GYR


@dataclass
class SimConfig:
    placement: str = "right_forearm"
    rate: float = 100.0          # output sample rate, Hz
    cutoff: float = 6.0          # low-pass cutoff applied to landmarks, Hz
    root_motion: bool = True     # add whole-body translation estimated from the image
    # Gravity in MediaPipe world coordinates (+y points down in the image).
    # Change it if the camera was tilted / rolled.
    gravity: tuple[float, float, float] = (0.0, G, 0.0)
    max_gap: float = 0.5         # warn when tracking is lost for longer than this, s


def _warn(msg: str) -> None:
    print(f"  warning: {msg}", file=sys.stderr)


def lowpass(x: np.ndarray, fs: float, cutoff: float | None, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth low-pass along axis 0."""
    if not cutoff or cutoff <= 0:
        return x
    nyq = fs / 2.0
    if cutoff >= 0.95 * nyq:
        _warn(f"cutoff {cutoff} Hz is too close to Nyquist ({nyq:.1f} Hz); using {0.8 * nyq:.1f} Hz")
        cutoff = 0.8 * nyq
    sos = butter(order, cutoff / nyq, output="sos")
    padlen = min(3 * (2 * len(sos) + 1), x.shape[0] - 1)
    return sosfiltfilt(sos, x, axis=0, padlen=padlen)


def fill_gaps(t: np.ndarray, x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Linearly interpolate frames where valid is False (any trailing shape)."""
    flat = x.reshape(len(x), -1).copy()
    for j in range(flat.shape[1]):
        flat[:, j] = np.interp(t, t[valid], flat[valid, j])
    return flat.reshape(x.shape)


def _longest_gap(t: np.ndarray, valid: np.ndarray) -> float:
    longest, start = 0.0, None
    for k, v in enumerate(valid):
        if not v and start is None:
            start = k
        elif v and start is not None:
            longest = max(longest, t[k] - t[start - 1])
            start = None
    return longest


def estimate_root_translation(pose: PoseSequence, world: np.ndarray, image: np.ndarray) -> np.ndarray:
    """Approximate hip-centre translation in metres (camera x/y plane only).

    MediaPipe world landmarks are hip-centred, so whole-body motion (squat
    descent, jumps, walking) is missing. We recover it from the hip centre's
    pixel trajectory, scaled by a robust metres-per-pixel factor obtained by
    comparing bone lengths in the world (x/y projection) and in the image.
    Depth motion toward/away from the camera is not recovered.
    """
    px = image[..., :2] * np.array([pose.width, pose.height])
    bones = [(11, 12), (23, 24), (11, 23), (12, 24), (23, 25), (24, 26),
             (25, 27), (26, 28), (11, 13), (12, 14), (13, 15), (14, 16)]
    ratios = []
    for a, b in bones:
        lw = np.linalg.norm(world[:, a, :2] - world[:, b, :2], axis=1)
        lp = np.linalg.norm(px[:, a] - px[:, b], axis=1)
        ok = lp > 10
        ratios.append(lw[ok] / lp[ok])
    ratios = np.concatenate(ratios)
    if ratios.size == 0:
        _warn("could not estimate image scale; root motion disabled")
        return np.zeros((len(world), 3))
    scale = float(np.median(ratios))
    hip_px = px[:, [LANDMARKS["left_hip"], LANDMARKS["right_hip"]]].mean(axis=1)
    trans = np.zeros((len(world), 3))
    trans[:, :2] = (hip_px - hip_px[0]) * scale
    return trans


def _point(lm: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    return lm[:, landmark_indices(names)].mean(axis=1)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def segment_frame(lm: np.ndarray, placement: Placement, t: np.ndarray | None = None):
    """Return (R, position): (N,3,3) sensor->world rotations and (N,3) sensor positions."""
    prox, dist = _point(lm, placement.proximal), _point(lm, placement.distal)
    x = _unit(dist - prox)
    hint = _point(lm, placement.ref_to) - _point(lm, placement.ref_from)
    # The reference direction is useless when it is (nearly) parallel to the
    # segment axis, e.g. a straight elbow for the upper arm. Interpolate it
    # from neighbouring good frames instead.
    sin_angle = np.linalg.norm(np.cross(x, _unit(hint)), axis=1)
    bad = ~(sin_angle > 0.25)
    if bad.all():
        raise ValueError(f"Reference direction for '{placement.name}' is degenerate in every frame")
    if bad.any():
        _warn(f"segment roll poorly defined in {bad.mean():.0%} of frames; interpolated")
        tt = np.arange(len(lm)) if t is None else t
        hint = fill_gaps(tt, hint, ~bad)
    z = _unit(np.cross(x, hint))
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=-1)  # columns = sensor axes expressed in world
    position = prox + placement.fraction * (dist - prox)
    return R, position


def body_angular_velocity(rot: Rotation, dt: float) -> np.ndarray:
    """Body-frame angular velocity (rad/s) by central differences on SO(3)."""
    n = len(rot)
    w = np.zeros((n, 3))
    if n < 2:
        return w
    if n > 2:
        w[1:-1] = (rot[:-2].inv() * rot[2:]).as_rotvec() / (2 * dt)
    w[0] = (rot[0].inv() * rot[1]).as_rotvec() / dt
    w[-1] = (rot[-2].inv() * rot[-1]).as_rotvec() / dt
    return w


def imu_from_trajectory(t: np.ndarray, R: np.ndarray, position: np.ndarray,
                        rate: float, gravity=(0.0, G, 0.0)) -> pd.DataFrame:
    """Ideal IMU readings for a rigid sensor following (R, position) sampled at times t."""
    t_out = np.arange(t[0], t[-1] + 1e-9, 1.0 / rate)
    acc_world = CubicSpline(t, position, axis=0)(t_out, 2)
    rot = RotationSpline(t, Rotation.from_matrix(R))(t_out)
    f_sensor = rot.inv().apply(acc_world - np.asarray(gravity, dtype=float))
    gyr = body_angular_velocity(rot, 1.0 / rate)
    q = rot.as_quat()  # x, y, z, w
    pos = CubicSpline(t, position, axis=0)(t_out)
    return pd.DataFrame({
        "time": t_out,
        **{c: f_sensor[:, i] for i, c in enumerate(ACC)},
        **{c: gyr[:, i] for i, c in enumerate(GYR)},
        "pos_x": pos[:, 0], "pos_y": pos[:, 1], "pos_z": pos[:, 2],
        "qx": q[:, 0], "qy": q[:, 1], "qz": q[:, 2], "qw": q[:, 3],
    })


def simulate_imu(pose: PoseSequence, cfg: SimConfig | None = None) -> pd.DataFrame:
    """Simulate the IMU signal a sensor on ``cfg.placement`` would have recorded.

    Output columns: time (s, video time), acc_* (m/s^2, specific force),
    gyr_* (rad/s), pos_* (m, world), q* (sensor->world quaternion), tracked.
    """
    cfg = cfg or SimConfig()
    placement = get_placement(cfg.placement)
    valid = pose.detected
    if valid.sum() < 8:
        raise ValueError("A person was detected in fewer than 8 frames; cannot simulate.")

    # Trim to the tracked span and interpolate short dropouts.
    first, last = np.flatnonzero(valid)[[0, -1]]
    sl = slice(first, last + 1)
    t, valid = pose.t[sl], valid[sl]
    gap = _longest_gap(t, valid)
    if gap > cfg.max_gap:
        _warn(f"tracking lost for up to {gap:.2f} s; signals there are interpolated guesses")
    world = fill_gaps(t, pose.world[sl], valid)
    image = fill_gaps(t, pose.image[sl], valid)

    if cfg.root_motion:
        world = world + estimate_root_translation(pose, world, image)[:, None, :]

    world = lowpass(world, pose.fps, cfg.cutoff)
    R, position = segment_frame(world, placement, t)
    df = imu_from_trajectory(t, R, position, cfg.rate, cfg.gravity)
    df["tracked"] = np.interp(df["time"], t, valid.astype(float)) > 0.5
    return df
