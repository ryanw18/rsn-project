"""Physics and end-to-end checks on synthetic data with known answers.

Run:  python tests/test_pipeline.py     (or: python -m pytest tests)
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from imu_sim import (CompareConfig, PoseSequence, RepConfig, SimConfig, compare,  # noqa: E402
                     compare_reps, load_imu_csv, simulate_imu)
from imu_sim.skeleton import LANDMARKS, NUM_LANDMARKS  # noqa: E402
from imu_sim.virtual_imu import G, imu_from_trajectory  # noqa: E402

GRAV = np.array([0.0, G, 0.0])


def test_static_sensor_reads_plus_one_g_up():
    t = np.arange(0, 3, 1 / 30)
    R = np.repeat(np.eye(3)[None], len(t), axis=0)
    df = imu_from_trajectory(t, R, np.zeros((len(t), 3)), 100.0, GRAV)
    # world +y is down, so "up" is -y: a resting accelerometer reads -g along +y.
    assert np.allclose(df[["acc_x", "acc_y", "acc_z"]].to_numpy(), [0, -G, 0], atol=1e-6)
    assert np.allclose(df[["gyr_x", "gyr_y", "gyr_z"]].to_numpy(), 0, atol=1e-9)


def test_constant_rotation_rate_and_centripetal_acc():
    w, r = 2.0, 0.4  # rad/s, m
    t = np.arange(0, 4, 1 / 60)
    rot = Rotation.from_rotvec(np.outer(w * t, [0, 0, 1]))  # spin about world z
    pos = rot.apply([r, 0, 0])                               # sensor on the rim
    df = imu_from_trajectory(t, rot.as_matrix(), pos, 100.0, np.zeros(3)).iloc[20:-20]
    gyr = df[["gyr_x", "gyr_y", "gyr_z"]].to_numpy()
    acc = df[["acc_x", "acc_y", "acc_z"]].to_numpy()
    assert np.allclose(gyr, [0, 0, w], atol=1e-3)
    # In the rotating sensor frame the centripetal acceleration points to -x.
    assert np.allclose(acc, [-r * w ** 2, 0, 0], atol=1e-2)


def synthetic_curl(duration=12.0, fps=30.0, seed=0, noise=0.002):
    """Standing body, right arm doing bicep curls with some forearm roll."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration, 1 / fps)
    base = np.zeros((NUM_LANDMARKS, 3))
    L = LANDMARKS
    for name, p in {
        "left_shoulder": (0.18, -0.5, 0), "right_shoulder": (-0.18, -0.5, 0),
        "left_hip": (0.1, 0, 0), "right_hip": (-0.1, 0, 0),
        "left_knee": (0.1, 0.45, 0), "right_knee": (-0.1, 0.45, 0),
        "left_ankle": (0.1, 0.9, 0), "right_ankle": (-0.1, 0.9, 0),
        "left_heel": (0.1, 0.95, 0.05), "right_heel": (-0.1, 0.95, 0.05),
        "left_foot_index": (0.1, 0.95, -0.15), "right_foot_index": (-0.1, 0.95, -0.15),
        "left_elbow": (0.2, -0.22, 0), "left_wrist": (0.2, 0.03, 0),
        "right_elbow": (-0.2, -0.22, 0), "nose": (0, -0.7, -0.05),
    }.items():
        base[L[name]] = p
    world = np.repeat(base[None], len(t), axis=0)
    # Elbow flexion angle and forearm roll as smooth functions of time.
    theta = 1.2 + 1.0 * np.sin(2 * np.pi * 0.35 * t)
    roll = 0.4 * np.sin(2 * np.pi * 0.2 * t + 0.5)
    elbow = world[:, L["right_elbow"]]
    fwd = np.column_stack([np.zeros_like(t), np.cos(theta), -np.sin(theta)])  # curl in y-z plane
    wrist = elbow + 0.25 * fwd
    lateral = np.column_stack([np.cos(roll), np.zeros_like(t), np.zeros_like(t)])
    lateral = lateral - (lateral * fwd).sum(1, keepdims=True) * fwd
    lateral /= np.linalg.norm(lateral, axis=1, keepdims=True)
    up = np.cross(fwd, lateral)
    lateral = np.cos(roll)[:, None] * lateral + np.sin(roll)[:, None] * up
    world[:, L["right_wrist"]] = wrist
    world[:, L["right_index"]] = wrist + 0.08 * fwd + 0.03 * lateral
    world[:, L["right_pinky"]] = wrist + 0.07 * fwd - 0.03 * lateral
    world[:, L["right_thumb"]] = wrist + 0.04 * fwd + 0.04 * lateral
    world += rng.normal(0, noise, world.shape)  # pose-estimation jitter
    image = np.zeros_like(world)
    image[..., 0] = 0.5 + world[..., 0] * 0.4
    image[..., 1] = 0.5 + world[..., 1] * 0.4
    world[40:43] = np.nan  # a short tracking dropout
    image[40:43] = np.nan
    return PoseSequence(t=t, world=world, image=image,
                        visibility=np.ones((len(t), NUM_LANDMARKS)),
                        fps=fps, width=1000, height=1000), theta, roll


def _curl_gyro_error(noise, cutoff):
    pose, theta, roll = synthetic_curl(noise=noise)
    sim = simulate_imu(pose, SimConfig(placement="right_forearm", rate=100, cutoff=cutoff))
    t = pose.t
    # Flexion and forearm roll are about orthogonal axes.
    expected = np.sqrt(np.gradient(theta, t) ** 2 + np.gradient(roll, t) ** 2)
    got = np.linalg.norm(sim[["gyr_x", "gyr_y", "gyr_z"]].to_numpy(), axis=1)
    exp_i = np.interp(sim["time"], t, expected)
    core = slice(100, -100)
    return (np.corrcoef(got[core], exp_i[core])[0, 1],
            np.sqrt(np.mean((got[core] - exp_i[core]) ** 2)))


def test_simulate_curl_gyro_exact_without_jitter():
    r, rmse = _curl_gyro_error(noise=0.0, cutoff=6.0)
    assert r > 0.999 and rmse < 0.02, (r, rmse)


def test_simulate_curl_gyro_with_jitter():
    # 2 mm landmark jitter on a 6 cm hand baseline is large after differentiation;
    # a lower cutoff is needed to keep the roll rate usable.
    r, rmse = _curl_gyro_error(noise=0.002, cutoff=3.0)
    assert r > 0.97 and rmse < 0.15, (r, rmse)


def test_compare_recovers_offset_mounting_and_units():
    pose, *_ = synthetic_curl(duration=15.0)
    sim = simulate_imu(pose, SimConfig(placement="right_forearm", rate=100))

    # Fake "real" recording: arbitrary mounting, 200 Hz, starts 2.5 s before
    # the video, gyro bias, noise, units g and deg/s, odd column names.
    rng = np.random.default_rng(1)
    mount = Rotation.from_euler("xyz", [30, -60, 110], degrees=True)
    offset = 2.5
    t_real = np.arange(0, sim["time"].iloc[-1] + offset + 1.0, 1 / 200)
    tv = t_real - offset
    acc = np.column_stack([np.interp(tv, sim["time"], sim[c]) for c in ("acc_x", "acc_y", "acc_z")])
    gyr = np.column_stack([np.interp(tv, sim["time"], sim[c]) for c in ("gyr_x", "gyr_y", "gyr_z")])
    acc = mount.apply(acc) + rng.normal(0, 0.15, acc.shape)
    gyr = mount.apply(gyr) + [0.02, -0.03, 0.01] + rng.normal(0, 0.03, gyr.shape)
    df = pd.DataFrame({"Timestamp (ms)": t_real * 1000 + 12345,
                       "AccX (g)": acc[:, 0] / G, "AccY (g)": acc[:, 1] / G, "AccZ (g)": acc[:, 2] / G,
                       "GyroX (deg/s)": np.rad2deg(gyr[:, 0]), "GyroY (deg/s)": np.rad2deg(gyr[:, 1]),
                       "GyroZ (deg/s)": np.rad2deg(gyr[:, 2])})
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "real.csv"
        df.to_csv(path, index=False)
        real = load_imu_csv(path, gyr_unit="deg/s")
        res = compare(sim, real, CompareConfig(), out_dir=Path(d) / "out")
        assert (Path(d) / "out" / "signals.png").exists()

    assert abs(res.offset_s - offset) < 0.03, res.offset_s
    err = (Rotation.from_matrix(res.mounting_rotation) * mount.inv()).magnitude()
    assert np.rad2deg(err) < 3, np.rad2deg(err)
    assert np.allclose(res.gyro_bias_rad_s, [0.02, -0.03, 0.01], atol=0.01)
    assert all(res.per_channel[c]["pearson_r"] > 0.9 for c in ("gyr_x", "gyr_y", "gyr_z"))



def synthetic_lateral_raise(rep_s, n_reps, peak_deg, rest_s=2.0, pause_s=1.0, fps=30.0, seed=0):
    """Straight right arm raised sideways in the camera plane, resting between reps."""
    rng = np.random.default_rng(seed)
    duration = rest_s + n_reps * (rep_s + pause_s) + rest_s
    t = np.arange(0, duration, 1 / fps)
    ang = np.zeros_like(t)
    for k in range(n_reps):
        s = (t - rest_s - k * (rep_s + pause_s)) / rep_s
        on = (s >= 0) & (s <= 1)
        ang[on] = np.radians(peak_deg) * (1 - np.cos(2 * np.pi * s[on])) / 2
    L = LANDMARKS
    world = np.zeros((len(t), NUM_LANDMARKS, 3))
    for name, p in {"left_shoulder": (0.18, -0.5, 0), "right_shoulder": (-0.18, -0.5, 0),
                    "left_hip": (0.1, 0, 0), "right_hip": (-0.1, 0, 0)}.items():
        world[:, L[name]] = p
    arm = np.column_stack([-np.sin(ang), np.cos(ang), np.zeros_like(t)])  # down -> out to the side
    sh = world[:, L["right_shoulder"]]
    world[:, L["right_elbow"]] = sh + 0.30 * arm
    wrist = sh + 0.55 * arm
    world[:, L["right_wrist"]] = wrist
    fwd = np.array([0.0, 0.0, -1.0])  # toward the camera
    world[:, L["right_index"]] = wrist + 0.08 * arm + 0.03 * fwd
    world[:, L["right_pinky"]] = wrist + 0.07 * arm - 0.03 * fwd
    world += rng.normal(0, 0.001, world.shape)
    image = 0.5 + 0.4 * world
    return PoseSequence(t=t, world=world, image=image, visibility=np.ones((len(t), NUM_LANDMARKS)),
                        fps=fps, width=1000, height=1000)


def test_compare_reps_handles_tempo_and_mounting():
    cfg = SimConfig(placement="right_forearm", rate=100, root_motion=False)
    ref = simulate_imu(synthetic_lateral_raise(rep_s=2.0, n_reps=5, peak_deg=90), cfg)
    slow = simulate_imu(synthetic_lateral_raise(rep_s=4.5, n_reps=6, peak_deg=80, rest_s=4.0, seed=1), cfg)

    # "Real" IMU: the slow attempt, sensor mounted at an arbitrary rotation, with noise.
    rng = np.random.default_rng(2)
    mount = Rotation.from_euler("xyz", [170, 15, -100], degrees=True)
    acc = mount.apply(slow[["acc_x", "acc_y", "acc_z"]].to_numpy(copy=True)) + rng.normal(0, 0.1, (len(slow), 3))
    gyr = mount.apply(slow[["gyr_x", "gyr_y", "gyr_z"]].to_numpy(copy=True)) + rng.normal(0, 0.02, (len(slow), 3))
    real = pd.DataFrame({"time": slow["time"], "acc_x": acc[:, 0], "acc_y": acc[:, 1], "acc_z": acc[:, 2],
                         "gyr_x": gyr[:, 0], "gyr_y": gyr[:, 1], "gyr_z": gyr[:, 2]})

    with tempfile.TemporaryDirectory() as d:
        res = compare_reps(ref, real, RepConfig(), out_dir=d)
        assert (Path(d) / "reps_timeline.png").exists() and (Path(d) / "reps.csv").exists()

    s = res.summary
    assert s["reference_reps"] == 5 and s["attempt_reps"] == 6, s
    assert abs(s["peak_deg"]["diff_vs_template"] + 10) < 3, s["peak_deg"]
    assert abs(s["tempo_ratio"]["mean"] - 2.25) < 0.3, s["tempo_ratio"]
    assert s["speed_peaks"]["attempt"]["mean"] == 2, s["speed_peaks"]
    err = (Rotation.from_matrix(res.mounting_rotation) * mount.inv()).magnitude()
    assert np.rad2deg(err) < 5, np.rad2deg(err)
    assert res.per_channel["acc_x"]["pearson_r"] > 0.9, res.per_channel

if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    sys.exit(1 if failed else 0)
