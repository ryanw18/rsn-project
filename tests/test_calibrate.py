import numpy as np
import pytest

from calibrate import fit_ellipsoid


def _distorted_sphere(n=2000, seed=0):
    """Points on a 50 uT sphere, squashed by a soft-iron matrix and shifted by a hard-iron offset (Tesla)."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    sphere = 50e-6 * v / np.linalg.norm(v, axis=1, keepdims=True)
    soft = np.array([[1.2, 0.1, 0.0], [0.1, 0.8, 0.05], [0.0, 0.05, 1.0]])
    hard = np.array([15e-6, -8e-6, 20e-6])
    return sphere @ soft.T + hard, hard


def test_fit_recovers_hard_iron_offset():
    mag, hard = _distorted_sphere()
    b, _ = fit_ellipsoid(mag)
    np.testing.assert_allclose(b, hard, atol=1e-8)


def test_calibrated_field_is_a_50uT_sphere():
    mag, _ = _distorted_sphere()
    b, A = fit_ellipsoid(mag)
    calibrated = (mag - b) @ A.T
    norms = np.linalg.norm(calibrated, axis=1)
    np.testing.assert_allclose(norms, 50e-6, rtol=1e-3)


def test_degenerate_data_raises():
    # All points on a plane -> not a valid ellipsoid
    rng = np.random.default_rng(1)
    flat = np.column_stack([rng.normal(size=(200, 2)) * 1e-5, np.zeros(200)])
    with pytest.raises(ValueError):
        fit_ellipsoid(flat)
