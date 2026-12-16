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
    acc = rotations.inv().apply(np.array([0.0, 0.0, G]))
    return to_wxyz(rotations), acc


def _swing(theta_deg, rest_n=200):
    theta = np.concatenate([np.zeros(rest_n), np.asarray(theta_deg, dtype=float)])
    rest = np.arange(len(theta)) < rest_n
    t = np.arange(len(theta)) / FS
    return t, theta, rest


def _gyro(still_s, moving_s, start_moving_s=2.0):
    t = np.arange(0, start_moving_s + still_s + moving_s, 1 / FS)
    speed = np.where((t >= start_moving_s) & (t < start_moving_s + still_s), 0.02, 1.0)
    return t, np.column_stack([speed, np.zeros_like(t), np.zeros_like(t)])


def test_find_initial_rest_finds_still_block():
    t, gyr = _gyro(still_s=8.0, moving_s=5.0)
    mask = find_initial_rest(t, gyr, threshold=0.15)
    assert mask.any()
    assert t[mask][0] >= 2.0 + 0.4
    assert t[mask][-1] <= 10.0 - 0.4
    assert np.linalg.norm(gyr[mask], axis=1).max() < 0.15


def test_find_initial_rest_accepts_rest_running_to_end_of_recording():
    t, gyr = _gyro(still_s=8.0, moving_s=0.0)
    assert find_initial_rest(t, gyr, threshold=0.15).any()


def test_find_initial_rest_ignores_single_noise_spike():
    t, gyr = _gyro(still_s=8.0, moving_s=2.0)
    gyr[int(5 * FS), 0] = 3.0
    mask = find_initial_rest(t, gyr, threshold=0.15)
    assert mask[int(5 * FS)]


def test_find_initial_rest_too_short_raises():
    t, gyr = _gyro(still_s=3.0, moving_s=5.0)
    with pytest.raises(RuntimeError):
        find_initial_rest(t, gyr, threshold=0.15)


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
    t, theta, rest = _swing(np.full(50, 60.0))
    twist = np.where(rest, 0.0, 80.0)[: len(theta)]
    rots = axis_rotation("x", theta) * axis_rotation("z", twist)
    quat, acc = _sensor_data(rots)
    elev, *_ = calculate_elevation_angle(t, acc, quat, rest)
    np.testing.assert_allclose(elev[~rest], 60.0, atol=1e-6)


def test_plane_drift_measures_horizontal_deviation():
    phi = 25.0
    t, theta, rest = _swing(np.full(50, 70.0))
    heading = np.where(rest, 0.0, phi)
    rots = axis_rotation("z", heading) * axis_rotation("x", theta)
    quat, acc = _sensor_data(rots)
    elev, v_arm, up, r_rest = calculate_elevation_angle(t, acc, quat, rest)
    ref_local = np.array([0.0, -1.0, 0.0])
    plane, _ = calculate_plane_drift(elev, v_arm, up, r_rest, reference_plane_local=ref_local)
    np.testing.assert_allclose(plane[~rest], phi, atol=1e-6)
    assert np.all(np.isnan(plane[rest]))


def test_plane_drift_learns_reference_from_first_bag():
    t, theta, rest = _swing(np.linspace(0, 80, 100))
    quat, acc = _sensor_data(axis_rotation("x", theta))
    elev, v_arm, up, r_rest = calculate_elevation_angle(t, acc, quat, rest)
    plane, ref_local = calculate_plane_drift(elev, v_arm, up, r_rest)
    assert np.nanmax(np.abs(plane)) < 1e-6
    assert np.linalg.norm(ref_local) == pytest.approx(1.0)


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
        assert 0 < r["concentric_s"] + r["eccentric_s"] <= r["duration_s"]


def test_segment_reps_splits_back_to_back_reps():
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


def test_combine_raise_directions_reports_spread():
    from kinematics import combine_raise_directions

    a = np.array([1.0, 0.0, 0.0])
    b = np.array([np.cos(np.radians(10)), np.sin(np.radians(10)), 0.0])
    mean, spread = combine_raise_directions([a, b])
    assert np.isclose(np.linalg.norm(mean), 1.0)
    assert np.allclose(spread, 5.0, atol=0.1)


def test_auto_find_initial_rest_picks_loosest_needed_threshold():
    from kinematics import auto_find_initial_rest

    t, gyr = _gyro(still_s=8.0, moving_s=5.0)
    gyr[:, 0] = np.where(gyr[:, 0] < 0.5, 0.22, gyr[:, 0])
    mask, thr = auto_find_initial_rest(t, gyr)
    assert mask.any() and thr == 0.25


def _hold_rep(raise_s, hold_s, drop_s, peak=85.0, noise_deg=0.4, seed=0):
    dt = 1 / FS
    up = peak * (1 - np.cos(np.pi * np.arange(0, raise_s, dt) / raise_s)) / 2
    hold = np.full(int(hold_s / dt), peak)
    down = peak * (1 + np.cos(np.pi * np.arange(0, drop_s, dt) / drop_s)) / 2
    rest = np.zeros(int(3 / dt))
    elev = np.concatenate([rest, up, hold, down, rest])
    elev = np.clip(elev + np.random.default_rng(seed).normal(0, noise_deg, len(elev)), 0, None)
    reps, _ = _segment(elev)
    assert len(reps) == 1
    return reps[0]


def test_hold_at_top_does_not_hide_a_fast_drop():
    for seed in range(10):
        r = _hold_rep(raise_s=3.0, hold_s=3.0, drop_s=0.4, seed=seed)
        assert r["eccentric_s"] < 0.6
        assert r["concentric_s"] > 1.5


def test_hold_at_top_does_not_inflate_a_slow_drop_or_raise():
    r = _hold_rep(raise_s=3.0, hold_s=3.0, drop_s=3.0)
    assert 1.5 < r["concentric_s"] < 2.2
    assert 1.5 < r["eccentric_s"] < 2.2
