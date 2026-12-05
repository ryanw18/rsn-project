"""MediaPipe pose landmark names and the IMU placements that can be simulated.

A placement describes the rigid body segment the IMU is strapped to:

* ``proximal`` -> ``distal`` defines the segment's long axis (sensor x-axis).
* ``ref_from`` -> ``ref_to`` is a second direction used to fix rotation about
  that axis. It is orthogonalised against x to give the sensor y-axis, and
  z = x cross y.
* ``fraction`` says where along the segment the sensor sits
  (0 = proximal joint, 1 = distal joint).

Each endpoint is a tuple of landmark names; when it has several names their
mean is used (e.g. the hip centre is the mean of both hips).

The simulated sensor axes are *segment* axes. The real IMU will almost never
be mounted with its axes exactly along them, so ``compare`` estimates the
fixed mounting rotation from data.
"""
from __future__ import annotations

from dataclasses import dataclass

LANDMARK_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]
LANDMARKS = {name: i for i, name in enumerate(LANDMARK_NAMES)}
NUM_LANDMARKS = len(LANDMARK_NAMES)  # 33

# Skeleton edges, used only for drawing the preview video.
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (15, 17), (15, 19), (17, 19), (15, 21), (16, 18), (16, 20), (18, 20), (16, 22),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
]


@dataclass(frozen=True)
class Placement:
    name: str
    proximal: tuple[str, ...]
    distal: tuple[str, ...]
    ref_from: tuple[str, ...]
    ref_to: tuple[str, ...]
    fraction: float
    description: str


HIPS = ("left_hip", "right_hip")
SHOULDERS = ("left_shoulder", "right_shoulder")


def _sided(s: str) -> list[Placement]:
    return [
        Placement(f"{s}_forearm", (f"{s}_elbow",), (f"{s}_wrist",),
                  (f"{s}_pinky",), (f"{s}_index",), 0.85,
                  f"{s.title()} wrist / watch position on the forearm"),
        Placement(f"{s}_hand", (f"{s}_wrist",), (f"{s}_index", f"{s}_pinky"),
                  (f"{s}_pinky",), (f"{s}_index",), 0.5,
                  f"Back of the {s} hand"),
        Placement(f"{s}_upper_arm", (f"{s}_shoulder",), (f"{s}_elbow",),
                  (f"{s}_elbow",), (f"{s}_wrist",), 0.5,
                  f"{s.title()} upper arm / biceps (roll is undefined when the elbow is straight)"),
        Placement(f"{s}_thigh", (f"{s}_hip",), (f"{s}_knee",),
                  ("left_hip",), ("right_hip",), 0.5,
                  f"Middle of the {s} thigh"),
        Placement(f"{s}_shank", (f"{s}_knee",), (f"{s}_ankle",),
                  (f"{s}_heel",), (f"{s}_foot_index",), 0.5,
                  f"{s.title()} shin / lower leg"),
        Placement(f"{s}_foot", (f"{s}_heel",), (f"{s}_foot_index",),
                  (f"{s}_ankle",), (f"{s}_knee",), 0.4,
                  f"Top of the {s} foot / shoe"),
    ]


PLACEMENTS: dict[str, Placement] = {
    p.name: p for p in [
        *_sided("left"), *_sided("right"),
        Placement("pelvis", HIPS, SHOULDERS, ("left_hip",), ("right_hip",), 0.0,
                  "Sacrum / lower back, at the hip centre"),
        Placement("chest", HIPS, SHOULDERS, ("left_shoulder",), ("right_shoulder",), 0.8,
                  "Sternum / upper trunk"),
    ]
}


def landmark_indices(names: tuple[str, ...]) -> list[int]:
    try:
        return [LANDMARKS[n] for n in names]
    except KeyError as e:
        raise KeyError(f"Unknown landmark {e}. Valid names: {', '.join(LANDMARK_NAMES)}") from None


def get_placement(name: str) -> Placement:
    try:
        return PLACEMENTS[name]
    except KeyError:
        raise KeyError(
            f"Unknown placement '{name}'. Choose one of: {', '.join(sorted(PLACEMENTS))}"
        ) from None
