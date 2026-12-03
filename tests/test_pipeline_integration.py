"""End-to-end check on the recorded bags. Skipped when the (gitignored) .mcap data isn't present."""
import glob
import os

import pytest

pytest.importorskip("vqf")
pytest.importorskip("mcap_ros2")
from kinematics import (
    calculate_arm_twist,
    calculate_elevation_angle,
    calculate_plane_drift,
    find_initial_rest,
    get_rotations,
    segment_reps,
)
from scorer import evaluate_set

DATA = os.path.join(os.path.dirname(__file__), "..", "src", "data")
CAL = os.path.join(os.path.dirname(__file__), "..", "src", "config", "mag_cal.json")

pytestmark = pytest.mark.skipif(
    not glob.glob(os.path.join(DATA, "good_form_1", "*.mcap")), reason="recorded bag data not available"
)


def _analyze(name, thr=0.15, ref=None):
    t, acc, gyr, _, quat = get_rotations(os.path.join(DATA, name), cal_path=CAL)
    rest = find_initial_rest(t, gyr, threshold=thr)
    elev, v_arm, up, r_rest = calculate_elevation_angle(t, acc, quat, rest)
    plane, ref = calculate_plane_drift(elev, v_arm, up, r_rest, reference_plane_local=ref)
    twist = calculate_arm_twist(quat, elev, up, r_rest)
    return evaluate_set(segment_reps(t, gyr, elev, plane, twist)), ref


def test_good_form_bag_has_all_good_reps():
    summary, _ = _analyze("good_form_1")
    assert summary["total_reps"] >= 10
    assert summary["good_reps"] == summary["total_reps"]


@pytest.mark.parametrize("name, thr, failed_check", [
    ("too_high", 0.15, "Height"),
    ("too_low", 0.25, "Height"),
    ("fast_choppy", 0.15, "Raise speed"),
])
def test_bad_form_bags_are_flagged(name, thr, failed_check):
    _, ref = _analyze("good_form_1")
    summary, _ = _analyze(name, thr, ref)
    assert summary["good_reps"] == 0
    # the expected fault must actually be among the reasons reps failed
    assert any(r["checks"][failed_check]["passed"] is False for r in summary["rep_results"])
