import json
import numpy as np
from vqf import VQF
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, savgol_filter
from scipy.spatial.transform import Rotation

from bag_reader import read_bag


def get_rotations(bag_path: str, cal_path: str = "config/mag_cal.json"):
    
    data = read_bag(bag_path)
    t = data["time"]

    gyr = np.column_stack([data["gyro_x"], data["gyro_y"], data["gyro_z"]])
    acc = np.column_stack([data["acc_x"], data["acc_y"], data["acc_z"]])
    mag_raw = np.column_stack([data["mag_x"], data["mag_y"], data["mag_z"]])

    with open(cal_path, "r") as f:
        cal = json.load(f)
        
    b = np.array(cal["b"])
    A = np.array(cal["A"])
    mag_cal = (mag_raw - b) @ A.T

    # VQF assumes a constant sample rate. If message timestamps jitter or drop samples,
    # resample everything onto a uniform grid first.
    dt = float(np.median(np.diff(t)))
    if np.max(np.abs(np.diff(t) - dt)) > 0.2 * dt:
        print(f"Timestamps are irregular (max gap error {np.max(np.abs(np.diff(t) - dt)) / dt:.0%} of dt); resampling to {1/dt:.1f} Hz")
        t_uniform = np.arange(t[0], t[-1], dt)
        interp = lambda x: np.column_stack([np.interp(t_uniform, t, x[:, k]) for k in range(3)])
        gyr, acc, mag_cal, t = interp(gyr), interp(acc), interp(mag_cal), t_uniform
    print(f"Loaded {len(t)} samples. Duration: {t[-1]:.1f} s")

    # VQF:
    # Loops through the entire recording, combining the three sensors at every timestamp:
    #     gyroscope: integrated to track fast rotation smoothly (its bias is estimated and removed)
    #     accelerometer: corrects tilt (roll/pitch) by locking onto gravity, so tilt never drifts
    #     calibrated magnetometer: corrects heading (yaw); if the field is disturbed, VQF rejects
    #         it and heading can drift, which would show up as fake plane drift
    # For every timestamp, gives a rotation quaternion [w, x, y, z] (sensor frame -> world frame, z up)

    vqf = VQF(dt)
    out = vqf.updateBatch(gyr, acc, mag_cal)
    quat = out["quat9D"]

    print("VQF output shape:", quat.shape)
    return t, acc, gyr, mag_cal, quat


def find_initial_rest(
    t: np.ndarray,
    gyr: np.ndarray,
    threshold: float = 0.25,
    min_duration_s: float = 5.0,
    ignore_first_s: float = 2.0,
    pad_s: float = 0.5,
):
    """
    Finds the first continuous stationary block (gyro speed < threshold, in rad/s) lasting
    >= min_duration_s, ignoring the first ignore_first_s seconds. Returns a boolean mask trimmed by
    pad_s at each end. Gyro speed is median-filtered over ~0.3 s first so a single noise spike
    doesn't split a rest period, and a rest that runs to the end of the recording is accepted.
    Assumes the arm is hanging at your side during this window.
    """
    dt = float(np.median(np.diff(t)))
    win = max(1, int(0.3 / dt)) | 1  # odd window length
    gyro_speed = median_filter(np.linalg.norm(gyr, axis=1), size=win, mode="nearest")
    is_still = (gyro_speed < threshold) & (t >= ignore_first_s)

    # Contiguous True runs as [start, end) index pairs (works for runs touching either end)
    edges = np.diff(np.concatenate([[0], is_still.astype(int), [0]]))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)

    min_samples = int(min_duration_s / dt)
    pad = int(pad_s / dt)
    for s, e in zip(starts, ends):
        if e - s >= min_samples:
            mask = np.zeros(len(t), dtype=bool)
            mask[s + pad : e - pad] = True
            print(f"Auto-detected rest window: {t[s + pad]:.1f}s to {t[e - pad - 1]:.1f}s")
            return mask

    raise RuntimeError(f"Could not find an initial stationary rest period of {min_duration_s:.0f}+ seconds")


def calculate_elevation_angle(
    t: np.ndarray,
    acc: np.ndarray,
    quat_wxyz: np.ndarray,
    rest_mask: np.ndarray
):
    """
    Elevation = angle between the arm's current direction and its direction during the rest window
    (0° = arm hanging, 90° = horizontal). It is unsigned: forward and sideways raises look the same.
    Assumes the arm hangs vertically during rest, so the accelerometer's "up" axis in the sensor frame
    is the arm axis.
    """
    # Convert VQF quaternions to SciPy format [x, y, z, w]
    quat_xyzw = np.column_stack([quat_wxyz[:, 1:], quat_wxyz[:, 0]])
    rotations = Rotation.from_quat(quat_xyzw)

    # Sanity check: the rest window should be (nearly) motionless
    r_mean = rotations[rest_mask].mean()
    spread_deg = np.degrees((r_mean.inv() * rotations[rest_mask]).magnitude())
    if np.percentile(spread_deg, 95) > 3.0:
        print(f"WARNING: orientation varies by {np.percentile(spread_deg, 95):.1f}° (95th pct) during the rest window; "
              "elevation/plane references may be unreliable")

    # Average accelerometer reading rotated into the world frame during rest = world 'up' (gravity reaction)
    acc_world_rest = rotations[rest_mask].apply(acc[rest_mask]).mean(axis=0)
    up_world = acc_world_rest / np.linalg.norm(acc_world_rest)

    # Express 'up' in the sensor frame at rest: this is the sensor-frame axis that points along the arm
    r_rest_mean = r_mean
    u_arm_local = r_rest_mean.inv().apply(up_world)

    # Rotate that arm axis into the world frame at every timestamp
    v_arm_world = rotations.apply(u_arm_local)

    # Elevation angle: angle between current arm axis and world up (= the arm axis at rest)
    cos_elev = np.clip(v_arm_world @ up_world, -1.0, 1.0)
    elevation_deg = np.degrees(np.arccos(cos_elev))

    return elevation_deg, v_arm_world, up_world, r_rest_mean


def calculate_plane_drift(
    elevation_deg: np.ndarray,
    v_arm_world: np.ndarray,
    up_world: np.ndarray,
    r_rest_mean: Rotation,
    reference_plane_local: np.ndarray | None = None,
):
    """
    Computes heading-independent horizontal plane drift (deg).
    - Pass reference_plane_local=None on a good-rep bag to learn your personal raise
      plane relative to your resting arm/body orientation.
    - Pass that returned reference_plane_local into any later bag, regardless of which
      compass direction you are facing.
    Assumes the sensor sits on the arm the same way (including twist about the arm) in every bag,
    since the rest orientation is what carries the heading.
    Output is the signed angle about 'up' (counter-clockwise from above is positive) between the arm's
    horizontal direction and the reference raise direction.
    """
    # Remove vertical component to get horizontal floor projection of the arm
    v_vert = (v_arm_world @ up_world)[:, None] * up_world[None, :]
    v_horiz = v_arm_world - v_vert
    horiz_norm = np.linalg.norm(v_horiz, axis=1, keepdims=True)

    v_horiz_unit = np.zeros_like(v_horiz)
    valid = horiz_norm[:, 0] > 1e-6
    v_horiz_unit[valid] = v_horiz[valid] / horiz_norm[valid]

    if reference_plane_local is None:
        # Learn ideal raise direction in world frame during raised portions (> 25°)
        raised_mask = elevation_deg > 25.0
        mean_dir_world = v_horiz_unit[raised_mask].mean(axis=0)
        mean_dir_world /= np.linalg.norm(mean_dir_world)

        # Express that direction in the resting sensor frame so it rotates with your body
        reference_plane_local = r_rest_mean.inv().apply(mean_dir_world)
        reference_plane_dir = mean_dir_world
    else:
        # Rotate saved local raise direction into this session's world heading & flatten to floor
        dir_world = r_rest_mean.apply(reference_plane_local)
        dir_horiz = dir_world - (dir_world @ up_world) * up_world
        reference_plane_dir = dir_horiz / np.linalg.norm(dir_horiz)

    # Signed horizontal angle between current arm direction and reference plane
    cos_plane = np.clip(v_horiz_unit @ reference_plane_dir, -1.0, 1.0)
    sin_plane = np.cross(reference_plane_dir, v_horiz_unit) @ up_world
    plane_angle_deg = np.degrees(np.arctan2(sin_plane, cos_plane))

    # Hide angles when arm is hanging down (< 20°), since horizontal direction is just noise
    plane_angle_deg = np.where(elevation_deg >= 20.0, plane_angle_deg, np.nan)

    return plane_angle_deg, reference_plane_local


def calculate_arm_twist(
    quat_wxyz: np.ndarray,
    elevation_deg: np.ndarray,
    up_world: np.ndarray,
    r_rest_mean: Rotation,
):
    """
    Arm twist (deg): how far the arm has rotated about its own long axis (thumb up vs. thumb
    down/back) relative to the rest pose, using a swing-twist decomposition. Elevation and plane
    drift only use where the arm axis points, so they can't see this rotation.
    Twist is measured in the sensor frame about the arm axis (the sensor-frame direction of 'up'
    at rest), so it is independent of which way you face. Hidden (NaN) when the arm is hanging
    (< 20°), like plane drift. Sign depends on arm side and sensor mounting.
    """
    quat_xyzw = np.column_stack([quat_wxyz[:, 1:], quat_wxyz[:, 0]])
    rotations = Rotation.from_quat(quat_xyzw)

    u_arm_local = r_rest_mean.inv().apply(up_world)   # arm axis in the sensor frame
    rel = (r_rest_mean.inv() * rotations).as_quat()   # current sensor frame -> rest sensor frame
    twist_deg = np.degrees(2 * np.arctan2(rel[:, :3] @ u_arm_local, rel[:, 3]))
    twist_deg = (twist_deg + 180.0) % 360.0 - 180.0   # wrap to [-180, 180)

    return np.where(elevation_deg >= 20.0, twist_deg, np.nan)


def segment_reps(
    t: np.ndarray,
    gyr: np.ndarray,
    elevation_deg: np.ndarray,
    plane_angle_deg: np.ndarray,
    arm_twist_deg: np.ndarray,
    min_peak_deg: float = 30.0,
    min_rep_distance_s: float = 1.0,
    min_prominence_deg: float = 20.0,
):
    """
    Finds individual reps from the elevation curve and summarizes per-rep metrics,
    including arm twist, concentric/eccentric tempo and a dimensionless smoothness index (smoothness_idx).
    Reps whose peak is below min_peak_deg (or prominence below min_prominence_deg) are not detected,
    so keep these low enough that a genuinely shallow rep still shows up and gets scored "Too Low".
    """
    dt = float(np.median(np.diff(t)))
    min_dist_samples = int(min_rep_distance_s / dt)

    # Angular acceleration = derivative of angular velocity, via a Savitzky-Golay filter (~0.2 s window)
    # so sensor noise isn't amplified the way a raw finite difference would
    sg_win = max(5, int(0.2 / dt) | 1)
    ang_acc = savgol_filter(gyr, sg_win, polyorder=2, deriv=1, delta=dt, axis=0)  # rad/s^2
    ang_acc_mag = np.linalg.norm(ang_acc, axis=1)  # ||dω/dt||
    gyro_speed = np.linalg.norm(gyr, axis=1)

    # 1. Find the top of each rep (the prominence requirement ignores small bottom wiggles)
    peaks, _ = find_peaks(
        elevation_deg,
        height=min_peak_deg,
        distance=min_dist_samples,
        prominence=min_prominence_deg,
    )

    # Lowest point between each pair of neighbouring peaks. A rep's window can never extend past these,
    # so two reps that don't fully return to rest in between are split instead of merged.
    valleys = [int(a + np.argmin(elevation_deg[a:b + 1])) for a, b in zip(peaks[:-1], peaks[1:])]

    reps = []
    for rep_num, peak_idx in enumerate(peaks, start=1):
        left_bound = valleys[rep_num - 2] if rep_num > 1 else 0
        right_bound = valleys[rep_num - 1] if rep_num <= len(valleys) else len(t) - 1

        # Walk backward from peak until arm drops below 20° (start of rep) or we reach the previous rep
        start_idx = peak_idx
        while start_idx > left_bound and elevation_deg[start_idx] > 20.0:
            start_idx -= 1

        # Walk forward from peak until arm drops below 20° (end of rep) or we reach the next rep
        end_idx = peak_idx
        while end_idx < right_bound and elevation_deg[end_idx] > 20.0:
            end_idx += 1

        # Median plane drift over the upper part of the rep (elevation above 60% of this rep's peak,
        # so shallow reps still get enough samples). NaN if no valid samples.
        top_mask = np.zeros(len(t), dtype=bool)
        top_mask[start_idx : end_idx + 1] = True
        top_mask &= elevation_deg > 0.6 * elevation_deg[peak_idx]
        drift_vals = plane_angle_deg[top_mask]
        median_drift = float(np.nanmedian(drift_vals)) if np.any(np.isfinite(drift_vals)) else float("nan")
        twist_vals = arm_twist_deg[top_mask]
        median_twist = float(np.nanmedian(twist_vals)) if np.any(np.isfinite(twist_vals)) else float("nan")

        # Tempo breakdown: lifting (concentric) vs. lowering (eccentric)
        concentric_s = float(t[peak_idx] - t[start_idx])
        eccentric_s = float(t[end_idx] - t[peak_idx])

        # Smoothness index: RMS angular acceleration over the rep, made speed-independent by multiplying
        # by rep duration and dividing by peak angular speed. A smooth sinusoidal-like rep gives a
        # fairly constant value (~2-3) at any pace; jerky/momentum-driven reps give higher values.
        seg = slice(start_idx, end_idx + 1)
        rms_acc = float(np.sqrt(np.mean(ang_acc_mag[seg] ** 2)))
        smoothness_idx = rms_acc * float(t[end_idx] - t[start_idx]) / max(float(gyro_speed[seg].max()), 1e-6)

        reps.append({
            "rep": rep_num,
            "start_s": float(t[start_idx]),
            "peak_s": float(t[peak_idx]),
            "end_s": float(t[end_idx]),
            "duration_s": float(t[end_idx] - t[start_idx]),
            "concentric_s": concentric_s,
            "eccentric_s": eccentric_s,
            "max_elev_deg": float(elevation_deg[peak_idx]),
            "plane_drift_deg": median_drift,
            "arm_twist_deg": median_twist,
            "smoothness_idx": smoothness_idx,
        })

    return reps


def plot_pipeline(name, t, acc, gyr, mag_raw, mag_cal, quat, rest, elev, plane, reps, thr, ref_label):
    """One figure per recording: each panel is the output of one pipeline stage,
    top to bottom, so you can follow the data from raw sensors to per-rep metrics."""
    fig, axes = plt.subplots(7, 1, figsize=(12, 16), sharex=True)
    fig.suptitle(f"Pipeline walkthrough: {name}", fontsize=14, y=0.995)

    def shade_rest(ax):
        ax.fill_between(t, 0, 1, where=rest, transform=ax.get_xaxis_transform(),
                        color="gray", alpha=0.2, label="rest window")

    # 1. Raw gyro + accel (input to everything)
    ax = axes[0]
    ax.plot(t, np.linalg.norm(gyr, axis=1), color="tab:red", label="Gyro speed |ω| (rad/s)")
    ax.set_ylabel("Gyro (rad/s)")
    ax2 = ax.twinx()
    ax2.plot(t, np.linalg.norm(acc, axis=1), color="tab:blue", alpha=0.6, label="Accel magnitude (m/s²)")
    ax2.set_ylabel("Accel (m/s²)")
    ax.set_title("1. Raw IMU: how fast it rotates and total acceleration")
    ax.legend(loc="upper left"); ax2.legend(loc="upper right")

    # 2. Magnetometer calibration
    ax = axes[1]
    ax.plot(t, np.linalg.norm(mag_raw, axis=1), color="tab:gray", label="Raw |mag|")
    ax.plot(t, np.linalg.norm(mag_cal, axis=1), color="tab:green", label="Calibrated |mag| (hard/soft-iron removed)")
    ax.set_ylabel("Mag magnitude")
    ax.set_title("2. Magnetometer calibration: calibrated magnitude should be ~constant")
    ax.legend(loc="upper right")

    # 3. VQF orientation
    ax = axes[2]
    eul = Rotation.from_quat(np.column_stack([quat[:, 1:], quat[:, 0]])).as_euler("ZYX", degrees=True)
    ax.plot(t, np.unwrap(eul[:, 0], period=360), label="Yaw (deg)")
    ax.plot(t, eul[:, 1], label="Pitch (deg)")
    ax.plot(t, eul[:, 2], label="Roll (deg)")
    ax.set_ylabel("Orientation (deg)")
    ax.set_title("3. VQF sensor fusion (gyro + accel + mag) -> sensor orientation in world frame")
    ax.legend(loc="upper right", ncol=3)

    # 4. Rest detection
    ax = axes[3]
    ax.plot(t, np.linalg.norm(gyr, axis=1), color="tab:red", label="Gyro speed |ω|")
    ax.axhline(thr, color="k", linestyle="--", label=f"Stillness threshold ({thr} rad/s)")
    shade_rest(ax)
    ax.set_ylim(0, max(1.0, 3 * thr))
    ax.set_ylabel("Gyro (rad/s)")
    ax.set_title("4. find_initial_rest: first 5+ s of stillness defines 'arm hanging down'")
    ax.legend(loc="upper right")

    # 5. Elevation
    ax = axes[4]
    ax.plot(t, elev, color="tab:blue", label="Arm elevation (deg)")
    shade_rest(ax)
    ax.axhline(90, color="g", linestyle="--", alpha=0.6, label="Shoulder height (90°)")
    ax.set_ylabel("Elevation (deg)")
    ax.set_title("5. calculate_elevation_angle: angle of arm away from its resting (down) direction")
    ax.legend(loc="upper right")

    # 6. Plane drift
    ax = axes[5]
    ax.plot(t, plane, color="tab:orange", label="Plane drift (deg, only when elevation ≥ 20°)")
    ax.axhline(0, color="k", linestyle="--", alpha=0.4, label=f"On reference plane ({ref_label})")
    ax.set_ylabel("Plane drift (deg)")
    ax.set_title("6. calculate_plane_drift: sideways deviation from the reference raise direction")
    ax.legend(loc="upper right")

    # 7. Rep segmentation
    ax = axes[6]
    ax.plot(t, elev, color="tab:blue", alpha=0.7, label="Arm elevation (deg)")
    for r in reps:
        ax.axvspan(r["start_s"], r["end_s"], color="tab:purple", alpha=0.15)
        ax.plot(r["peak_s"], r["max_elev_deg"], "v", color="tab:red", ms=9)
        ax.annotate(f"Rep {r['rep']}\n{r['max_elev_deg']:.0f}° peak\ndrift {r['plane_drift_deg']:+.0f}°",
                    (r["peak_s"], r["max_elev_deg"]), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8)
    ax.plot([], [], "v", color="tab:red", label="Rep peak")
    ax.set_ylabel("Elevation (deg)")
    ax.set_xlabel("Time (s)")
    ax.set_ylim(top=max(np.nanmax(elev) * 1.45, 150))
    ax.set_title(f"7. segment_reps: {len(reps)} reps found (shaded = elev > 20°), with per-rep peak height and plane drift")
    ax.legend(loc="upper left", ncol=2)

    fig.tight_layout()
    return fig

