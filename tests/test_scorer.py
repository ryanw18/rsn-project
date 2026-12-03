import numpy as np
import pytest

from scorer import CHECKS, evaluate_rep, evaluate_set


def test_good_rep_passes_every_check(good_rep):
    res = evaluate_rep(good_rep)
    assert res["good"]
    assert res["problems"] == []
    assert res["warnings"] == []
    assert len(res["passed"]) == len(CHECKS)


@pytest.mark.parametrize(
    "field, value, check, text",
    [
        ("max_elev_deg", 60.0, "Height", "Too Low"),
        ("max_elev_deg", 120.0, "Height", "Too High"),
        ("plane_drift_deg", 35.0, "Plane", "Forward"),
        ("plane_drift_deg", -35.0, "Plane", "Backward"),
        ("arm_twist_deg", 60.0, "Arm rotation", "Rotated Arm"),
        ("arm_twist_deg", -60.0, "Arm rotation", "Rotated Arm"),
        ("concentric_s", 0.5, "Raise speed", "Rushed Raise"),
        ("eccentric_s", 0.5, "Lowering speed", "Rushed Lowering"),
        ("smoothness_idx", 12.0, "Smoothness", "Jerky"),
    ],
)
def test_single_failure_makes_rep_bad_and_names_the_cause(good_rep, field, value, check, text):
    good_rep[field] = value
    res = evaluate_rep(good_rep)
    assert not res["good"]
    assert res["checks"][check]["passed"] is False
    assert text in res["checks"][check]["detail"]
    # every other check should still pass
    assert [c for c, v in res["checks"].items() if v["passed"] is False] == [check]


def test_multiple_failures_are_all_reported(good_rep):
    good_rep.update(max_elev_deg=50.0, arm_twist_deg=70.0, smoothness_idx=10.0)
    res = evaluate_rep(good_rep)
    assert not res["good"]
    assert len(res["problems"]) == 3
    assert len(res["passed"]) == len(CHECKS) - 3


def test_values_exactly_at_threshold_pass(good_rep, cfg):
    good_rep.update(
        max_elev_deg=cfg.min_elev_deg,
        plane_drift_deg=cfg.max_plane_drift_deg,
        arm_twist_deg=cfg.max_arm_twist_deg,
        concentric_s=cfg.min_concentric_s,
        eccentric_s=cfg.min_eccentric_s,
        smoothness_idx=cfg.max_smoothness_idx,
    )
    assert evaluate_rep(good_rep)["good"]


def test_unmeasurable_drift_is_a_warning_not_a_failure(good_rep):
    good_rep["plane_drift_deg"] = np.nan
    res = evaluate_rep(good_rep)
    assert res["good"]
    assert res["checks"]["Plane"]["passed"] is None
    assert len(res["warnings"]) == 1


def test_drift_labels_are_configurable(good_rep):
    from scorer import FormThresholds

    good_rep["plane_drift_deg"] = 40.0
    cfg = FormThresholds(positive_drift_label="Left", negative_drift_label="Right")
    assert "Left" in evaluate_rep(good_rep, cfg)["problems"][0]


def test_evaluate_set_counts_good_reps(good_rep):
    bad_rep = dict(good_rep, rep=2, max_elev_deg=30.0)
    summary = evaluate_set([good_rep, bad_rep])
    assert summary["total_reps"] == 2
    assert summary["good_reps"] == 1
    assert [r["good"] for r in summary["rep_results"]] == [True, False]


def test_evaluate_set_empty():
    assert evaluate_set([]) == {"total_reps": 0, "good_reps": 0, "rep_results": []}
