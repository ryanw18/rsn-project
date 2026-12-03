from dataclasses import dataclass

import numpy as np


@dataclass
class FormThresholds:
    min_elev_deg: float = 75.0       # Below this -> "Too Low"
    max_elev_deg: float = 100.0      # Above this -> "Too High"
    max_plane_drift_deg: float = 20.0  # |drift| above this -> "Forward/Backward Drift"
    max_arm_twist_deg: float = 35.0  # |twist| above this -> "Rotated Arm" (good reps: within ~±20°)
    min_concentric_s: float = 1.0    # Raising faster than this -> "Rushed Raise" (good reps: >= ~1.3 s)
    min_eccentric_s: float = 1.25    # Lowering faster than this -> "Rushed Lowering" (good reps: >= ~1.65 s)
    max_smoothness_idx: float = 7.0  # Above this -> "Jerky / Swinging" (tune after printing your values)
    # Drift sign -> label. Which physical direction (forward/backward) positive drift means depends on
    # which arm the sensor is on and how it is mounted; verify with a deliberate forward swing, then swap if needed.
    positive_drift_label: str = "Forward"
    negative_drift_label: str = "Backward"


# Order the checks are evaluated and displayed in
CHECKS = ["Height", "Plane", "Arm rotation", "Raise speed", "Lowering speed", "Smoothness"]


def evaluate_rep(rep: dict, cfg: FormThresholds | None = None) -> dict:
    """
    Checks a single rep dictionary from segment_reps() against every form criterion.
    A rep is good only if every check passes; any single failure makes it bad.

    Returns:
      rep: rep number
      good: True if no check failed
      checks: {check name: {"passed": True/False/None, "detail": str}} (None = could not be measured)
      problems: details of every failed check
      passed: details of every passed check
      warnings: checks that could not be measured (these do not make a rep bad)
    """
    cfg = cfg or FormThresholds()
    checks = {}

    def record(name, passed, detail):
        checks[name] = {"passed": passed, "detail": detail}

    # Height
    elev = rep["max_elev_deg"]
    if elev < cfg.min_elev_deg:
        record("Height", False, f"Too Low ({elev:.0f}°)")
    elif elev > cfg.max_elev_deg:
        record("Height", False, f"Too High ({elev:.0f}°)")
    else:
        record("Height", True, f"Height OK ({elev:.0f}°)")

    # Plane drift
    drift = rep["plane_drift_deg"]
    if np.isnan(drift):
        record("Plane", None, "Plane drift could not be measured")
    elif abs(drift) > cfg.max_plane_drift_deg:
        direction = cfg.positive_drift_label if drift > 0 else cfg.negative_drift_label
        record("Plane", False, f"{direction} Drift ({drift:+.0f}°)")
    else:
        record("Plane", True, f"Plane OK ({drift:+.0f}°)")

    # Rotation of the arm about its own axis
    twist = rep["arm_twist_deg"]
    if np.isnan(twist):
        record("Arm rotation", None, "Arm rotation could not be measured")
    elif abs(twist) > cfg.max_arm_twist_deg:
        record("Arm rotation", False, f"Rotated Arm ({twist:+.0f}°)")
    else:
        record("Arm rotation", True, f"Arm Rotation OK ({twist:+.0f}°)")

    # Tempo
    con, ecc = rep["concentric_s"], rep["eccentric_s"]
    if con < cfg.min_concentric_s:
        record("Raise speed", False, f"Rushed Raise ({con:.1f}s)")
    else:
        record("Raise speed", True, f"Raise Speed OK ({con:.1f}s)")
    if ecc < cfg.min_eccentric_s:
        record("Lowering speed", False, f"Rushed Lowering ({ecc:.1f}s)")
    else:
        record("Lowering speed", True, f"Lowering Speed OK ({ecc:.1f}s)")

    # Smoothness
    smooth = rep["smoothness_idx"]
    if smooth > cfg.max_smoothness_idx:
        record("Smoothness", False, f"Jerky / Swinging (index {smooth:.1f})")
    else:
        record("Smoothness", True, f"Smooth (index {smooth:.1f})")

    return {
        "rep": rep["rep"],
        "good": not any(c["passed"] is False for c in checks.values()),
        "checks": checks,
        "problems": [c["detail"] for c in checks.values() if c["passed"] is False],
        "passed": [c["detail"] for c in checks.values() if c["passed"] is True],
        "warnings": [c["detail"] for c in checks.values() if c["passed"] is None],
    }


def evaluate_set(reps: list[dict], cfg: FormThresholds | None = None) -> dict:
    """
    Evaluates every rep in a set and counts how many had good form (no failed checks).
    """
    rep_results = [evaluate_rep(r, cfg) for r in reps]
    return {
        "total_reps": len(rep_results),
        "good_reps": sum(r["good"] for r in rep_results),
        "rep_results": rep_results,
    }
