import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("vqf")
from conftest import FS, axis_rotation, elevation_profile, to_wxyz
from kinematics import (
    calculate_arm_twist,
    calculate_elevation_angle,
    calculate_plane_drift,
    find_initial_rest,
    segment_reps,
)

G = 9.81


def _sensor_data(rotations):
    """Accelerometer readings (sensor frame) for a sensor with the given sensor->world rotations."""
    acc = rotations.inv().apply(np.array([0.0, 0.0, G]))
    return to_wxyz(rotations), acc


def _swing(theta_deg, rest_n=200):
    """Rest (identity) followed by the arm swinging out by theta_deg about the world x-axis."""
    theta = np.concatenate([np.zeros(rest_n), np.asarray(theta_deg, dtype=float)])
    rest = np.arange(len(theta)) < rest_n
    t = np.arange(len(theta)) / FS
    return t, theta, rest


# ---------- find_initial_rest ----------

def _gyro(still_s, moving_s, start_moving_s=2.0):
    t = np.arange(0, start_moving_s + still_s + moving_s, 1 / FS)
    speed = np.where((t >= start_moving_s) & (t < start_moving_s + still_s), 0.02, 1.0)
    return t, np.column_stack([speed, np.zeros_like(t), np.zeros_like(t)])


def test_find_initial_rest_finds_still_block():
    t, gyr = _gyro(still_s=8.0, moving_s=5.0)
    mask = find_initial_rest(t, gyr, threshold=0.15)
    assert mask.any()
    assert t[mask][0] >= 2.0 + 0.4          # trimmed from the start of the still block
    assert t[mask][-1] <= 10.0 - 0.4        # and from the end
    assert np.linalg.norm(gyr[mask], axis=1).max() < 0.15


def test_find_initial_rest_accepts_rest_running_to_end_of_recording():
    t, gyr = _gyro(still_s=8.0, moving_s=0.0)
    assert find_initial_rest(t, gyr, threshold=0.15).any()


def test_find_initial_rest_ignores_single_noise_spike():
    t, gyr = _gyro(still_s=8.0, moving_s=2.0)
    gyr[int(5 * FS), 0] = 3.0  # one-sample spike in the middle of the rest
    mask = find_initial_rest(t, gyr, threshold=0.15)
    assert mask[int(5 * FS)]


def test_find_initial_rest_too_short_raises():
    t, gyr = _gyro(still_s=3.0, moving_s=5.0)
    with pytest.raises(RuntimeError):
        find_initial_rest(t, gyr, threshold=0.15)


# ---------- calculate_elevation_angle ----------

def test_elevation_matches_known_swing():
    t, theta, rest = _swing(np.linspace(0, 90, 100))
    quat, acc = _sensor_data(axis_rotation("x", theta))
    elev, _, up, _ = calculate_elevation_angle(t, acc, quat, rest)
    np.testing.assert_allclose(up, [0, 0, 1], atol=1e-9)
    np.testing.assert_allclose(elev, theta, atol=1e-6)


def test_elevation_is_zero_at_rest():
    t, theta, rest = _swing(np.zeros(50))
    quat, acc = _sensor_data(axis_rotation("x", theta))
    elev, *_ = calculate_elevation_angle(t, acc, quat, rest)
    assert np.allclose(elev, 0, atol=1e-6)


def test_elevation_ignores_rotation_about_arm_axis():
    """Twisting the arm about its own axis must not change elevation (that's what twist is for)."""
    t, theta, rest = _swing(np.full(50, 60.0))
    twist = np.where(rest, 0.0, 80.0)[: len(theta)]
    rots = axis_rotation("x", theta) * axis_rotation("z", twist)
    quat, acc = _sensor_data(rots)
    elev, *_ = calculate_elevation_angle(t, acc, quat, rest)
    np.testing.assert_allclose(elev[~rest], 60.0, atol=1e-6)


# ---------- calculate_plane_drift ----------

def test_plane_drift_measures_horizontal_deviation():
    phi = 25.0
    t, theta, rest = _swing(np.full(50, 70.0))
    heading = np.where(rest, 0.0, phi)
    rots = axis_rotation("z", heading) * axis_rotation("x", theta)
    quat, acc = _sensor_data(rots)
    elev, v_arm, up, r_rest = calculate_elevation_angle(t, acc, quat, rest)
    ref_local = np.array([0.0, -1.0, 0.0])  # direction the arm moves in when raised about x
    plane, _ = calculate_plane_drift(elev, v_arm, up, r_rest, reference_plane_local=ref_local)
    np.testing.assert_allclose(plane[~rest], phi, atol=1e-6)
    assert np.all(np.isnan(plane[rest]))    # hidden while the arm hangs down


def test_plane_drift_learns_reference_from_first_bag():
    t, theta, rest = _swing(np.linspace(0, 80, 100))
    quat, acc = _sensor_data(axis_rotation("x", theta))
    elev, v_arm, up, r_rest = calculate_elevation_angle(t, acc, quat, rest)
    plane, ref_local = calculate_plane_drift(elev, v_arm, up, r_rest)
    assert np.nanmax(np.abs(plane)) < 1e-6   # a straight raise has zero drift from its own plane
    assert np.linalg.norm(ref_local) == pytest.approx(1.0)


# ---------- calculate_arm_twist ----------

@pytest.mark.parametrize("twist_deg", [-70.0, -30.0, 0.0, 30.0, 70.0])
def test_arm_twist_recovers_rotation_about_arm_axis(twist_deg):
    t, theta, rest = _swing(np.full(50, 70.0))
    twist = np.where(rest, 0.0, twist_deg)
    rots = axis_rotation("x", theta) * axis_rotation("z", twist)
    quat, acc = _sensor_data(rots)
    elev, _, up, r_rest = calculate_elevation_angle(t, acc, quat, rest)
    tw = calculate_arm_twist(quat, elev, up, r_rest)
    np.testing.assert_allclose(tw[~rest], twist_deg, atol=1e-6)
    assert np.all(np.isnan(tw[rest]))


def test_arm_twist_is_independent_of_facing_direction():
    t, theta, rest = _swing(np.full(50, 70.0))
    twist = np.where(rest, 0.0, 40.0)
    base = axis_rotation("x", theta) * axis_rotation("z", twist)
    results = []
    for heading in (0.0, 90.0, 200.0):
        rots = axis_rotation("z", heading) * base
        quat, acc = _sensor_data(rots)
        elev, _, up, r_rest = calculate_elevation_angle(t, acc, quat, rest)
        results.append(calculate_arm_twist(quat, elev, up, r_rest)[~rest])
    for r in results[1:]:
        np.testing.assert_allclose(r, results[0], atol=1e-6)


# ---------- segment_reps ----------

def _segment(elev, t=None):
    t = np.arange(len(elev)) / FS if t is None else t
    gyr = np.column_stack([np.radians(np.gradient(elev, 1 / FS)), np.zeros(len(t)), np.zeros(len(t))])
    zeros = np.zeros(len(t))
    return segment_reps(t, gyr, elev, zeros, zeros), t


def test_segment_reps_counts_reps_and_measures_peaks():
    t, elev = elevation_profile([80, 85, 90])
    reps, _ = _segment(elev, t)
    assert len(reps) == 3
    assert [round(r["max_elev_deg"]) for r in reps] == [80, 85, 90]
    for r in reps:
        assert r["start_s"] < r["peak_s"] < r["end_s"]
        assert r["duration_s"] == pytest.approx(r["concentric_s"] + r["eccentric_s"])


def test_segment_reps_splits_back_to_back_reps():
    """Arm never drops below 20° between reps -> they must still be two non-overlapping reps."""
    t, elev = elevation_profile([80, 80], valley_deg=30.0)
    reps, _ = _segment(elev, t)
    assert len(reps) == 2
    assert reps[0]["end_s"] <= reps[1]["start_s"]


def test_segment_reps_detects_shallow_rep():
    t, elev = elevation_profile([45])
    reps, _ = _segment(elev, t)
    assert len(reps) == 1 and reps[0]["max_elev_deg"] == pytest.approx(45, abs=1)


def test_segment_reps_no_motion_gives_no_reps():
    reps, _ = _segment(np.zeros(400))
    assert reps == []


def test_slow_and_fast_smooth_reps_have_similar_smoothness_index():
    slow, _ = _segment(elevation_profile([80], rep_s=5.0)[1])
    fast, _ = _segment(elevation_profile([80], rep_s=2.0)[1])
    assert slow[0]["smoothness_idx"] == pytest.approx(fast[0]["smoothness_idx"], rel=0.3)
