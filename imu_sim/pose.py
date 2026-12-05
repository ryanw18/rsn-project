"""Step 1: video -> per-frame 3D body landmarks (MediaPipe Pose Landmarker)."""
from __future__ import annotations

import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .skeleton import NUM_LANDMARKS, POSE_CONNECTIONS

MODEL_URLS = {
    v: ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        f"pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task")
    for v in ("lite", "full", "heavy")
}
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def ensure_model(variant: str = "full") -> Path:
    """Return the path to the pose model, downloading it on first use."""
    if variant not in MODEL_URLS:
        raise ValueError(f"model must be one of {list(MODEL_URLS)}")
    path = MODEL_DIR / f"pose_landmarker_{variant}.task"
    if not path.exists():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MediaPipe pose model ({variant}) to {path} ...", file=sys.stderr)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URLS[variant], tmp)
        tmp.replace(path)
    return path


@dataclass
class PoseSequence:
    """Landmarks for every video frame. Frames without a detected person are NaN.

    world:  (N, 33, 3) metres, origin at the hip centre, axes aligned with the
            camera: +x right, +y down, +z away from the camera.
    image:  (N, 33, 3) normalised image coords (x, y in [0, 1], z relative depth).
    """
    t: np.ndarray
    world: np.ndarray
    image: np.ndarray
    visibility: np.ndarray
    fps: float
    width: int
    height: int
    video: str = ""

    @property
    def detected(self) -> np.ndarray:
        return ~np.isnan(self.world[:, 0, 0])

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path, t=self.t, world=self.world, image=self.image, visibility=self.visibility,
            fps=self.fps, width=self.width, height=self.height, video=self.video,
        )

    @classmethod
    def load(cls, path: str | Path) -> "PoseSequence":
        d = np.load(path, allow_pickle=False)
        return cls(t=d["t"], world=d["world"], image=d["image"], visibility=d["visibility"],
                   fps=float(d["fps"]), width=int(d["width"]), height=int(d["height"]),
                   video=str(d["video"]))


def _draw_skeleton(frame: np.ndarray, pts_norm: np.ndarray, vis: np.ndarray) -> None:
    h, w = frame.shape[:2]
    pts = np.column_stack([pts_norm[:, 0] * w, pts_norm[:, 1] * h]).astype(int)
    for a, b in POSE_CONNECTIONS:
        if vis[a] > 0.5 and vis[b] > 0.5:
            cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (0, 255, 0), 2, cv2.LINE_AA)
    for i, p in enumerate(pts):
        if vis[i] > 0.5:
            cv2.circle(frame, tuple(p), 3, (0, 0, 255), -1, cv2.LINE_AA)


def extract_pose(video_path: str | Path, model: str = "full",
                 preview_path: str | Path | None = None,
                 fps_override: float | None = None) -> PoseSequence:
    """Run MediaPipe pose tracking on every frame of a video."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    fps = fps_override or cap.get(cv2.CAP_PROP_FPS)
    if not fps or not np.isfinite(fps) or fps <= 1:
        raise ValueError("Video has no usable frame rate; pass --fps.")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    writer = None
    if preview_path:
        writer = cv2.VideoWriter(str(preview_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (width, height))

    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_model(model))),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    nan_pts = np.full((NUM_LANDMARKS, 3), np.nan)
    world, image, vis = [], [], []
    landmarker = vision.PoseLandmarker.create_from_options(options)
    try:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                int(round(i * 1000.0 / fps)),
            )
            if result.pose_world_landmarks:
                wl, nl = result.pose_world_landmarks[0], result.pose_landmarks[0]
                world.append([[p.x, p.y, p.z] for p in wl])
                image.append([[p.x, p.y, p.z] for p in nl])
                vis.append([p.visibility if p.visibility is not None else 1.0 for p in nl])
                if writer is not None:
                    _draw_skeleton(frame, np.asarray(image[-1]), np.asarray(vis[-1]))
            else:
                world.append(nan_pts)
                image.append(nan_pts)
                vis.append(np.zeros(NUM_LANDMARKS))
            if writer is not None:
                writer.write(frame)
            i += 1
            if total and i % max(1, total // 20) == 0:
                print(f"  pose: {i}/{total} frames", file=sys.stderr)
    finally:
        landmarker.close()
        cap.release()
        if writer is not None:
            writer.release()

    if not world:
        raise ValueError(f"No frames could be read from {video_path}")
    seq = PoseSequence(
        t=np.arange(len(world)) / fps,
        world=np.asarray(world, dtype=float),
        image=np.asarray(image, dtype=float),
        visibility=np.asarray(vis, dtype=float),
        fps=float(fps), width=width, height=height, video=str(video_path),
    )
    rate = seq.detected.mean()
    print(f"  pose: person detected in {rate:.0%} of {len(world)} frames", file=sys.stderr)
    return seq
