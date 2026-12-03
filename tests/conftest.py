import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scorer import FormThresholds

FS = 40.0  # sample rate used by synthetic signals (Hz)


@pytest.fixture
def cfg():
    return FormThresholds()


@pytest.fixture
def good_rep():
    """A rep that passes every default check."""
    return {
        "rep": 1,
        "max_elev_deg": 85.0,
        "plane_drift_deg": 3.0,
        "arm_twist_deg": -10.0,
        "concentric_s": 2.0,
        "eccentric_s": 2.5,
        "smoothness_idx": 4.0,
    }


def to_wxyz(rotations: Rotation) -> np.ndarray:
    """SciPy rotations -> VQF-style [w, x, y, z] quaternions."""
    q = rotations.as_quat()  # [x, y, z, w]
    return np.column_stack([q[:, 3], q[:, :3]])


def elevation_profile(peaks_deg, rep_s=3.0, rest_s=1.0, valley_deg=0.0, fs=FS):
    """Elevation curve: rest, then one smooth bump per entry in peaks_deg, separated by valley_deg."""
    pieces = [np.full(int(rest_s * fs), valley_deg)]
    n = int(rep_s * fs)
    for peak in peaks_deg:
        x = np.linspace(0, np.pi, n)
        pieces.append(valley_deg + (peak - valley_deg) * np.sin(x) ** 2)
    pieces.append(np.full(int(rest_s * fs), valley_deg))
    elev = np.concatenate(pieces)
    return np.arange(len(elev)) / fs, elev


def axis_rotation(axis: str, angles_deg) -> Rotation:
    """Rotations about a single world axis ('x', 'y' or 'z') by each angle in degrees."""
    unit = {"x": [1.0, 0.0, 0.0], "y": [0.0, 1.0, 0.0], "z": [0.0, 0.0, 1.0]}[axis]
    return Rotation.from_rotvec(np.outer(np.radians(np.atleast_1d(angles_deg)), unit))
