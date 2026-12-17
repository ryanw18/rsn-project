"""Bridge between the IMU angles and the MuJoCo shoulder joints.

Body frame (same as arm.xml): x forward, y left, z up. Right-arm convention.

The IMU gives two numbers (kinematics.py):
  elev  = angle of the arm away from hanging straight down, 0..180 deg
  plane = signed horizontal angle from the lateral (side) direction,
          positive = counter-clockwise seen from above

The model's two shoulder hinges:
  shoulder_plane : hinge about +z      (swings the arm forward/back)
  shoulder_abd   : hinge about -x, child of shoulder_plane (raises the arm)

Arm direction for plane = phi, abduction = theta:
  d = -cos(theta) * z + sin(theta) * (cos(phi) * (-y) + sin(phi) * x)
Positive phi swings the arm forward. Left-arm data is mirrored to this convention.
Rotation about the arm's own axis is not observable from a bicep IMU and is omitted.
"""
import numpy as np


def shoulder_angles(elev_deg, plane_deg, arm="right"):
    """IMU angles -> (plane_rad, abd_rad) joint targets for the right-arm model."""
    if arm not in ("right", "left"):
        raise ValueError("arm must be 'right' or 'left'")
    sign = 1.0 if arm == "right" else -1.0   # mirror left arm into right-arm model
    return np.radians(sign * np.asarray(plane_deg)), np.radians(np.asarray(elev_deg))


def direction_from_angles(plane_rad, abd_rad):
    """Unit arm direction in the body frame (x fwd, y left, z up). Shape (..., 3)."""
    phi, th = np.asarray(plane_rad), np.asarray(abd_rad)
    x = np.sin(th) * np.sin(phi)
    y = -np.sin(th) * np.cos(phi)
    z = -np.cos(th)
    return np.stack([x, y, z], axis=-1)


def angles_from_direction(d):
    """Inverse of direction_from_angles. Returns (plane_rad, abd_rad)."""
    d = np.asarray(d)
    th = np.arccos(np.clip(-d[..., 2], -1.0, 1.0))
    phi = np.arctan2(d[..., 0], -d[..., 1])
    return phi, th
