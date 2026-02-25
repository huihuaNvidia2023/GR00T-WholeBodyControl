"""Quaternion utilities for heading compensation and orientation math.

All quaternions use (w, x, y, z) convention.
"""

import numpy as np


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Return conjugate of quaternion (w, x, y, z)."""
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two quaternions (w, x, y, z)."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector v by quaternion q (w, x, y, z)."""
    v_quat = np.array([0.0, v[0], v[1], v[2]])
    return quat_mul(quat_mul(q, v_quat), quat_conjugate(q))[1:]


def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector v by the inverse of quaternion q (w, x, y, z)."""
    return quat_rotate(quat_conjugate(q), v)


def quat_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """Convert quaternion (w, x, y, z) to 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def extract_yaw_quat(q: np.ndarray) -> np.ndarray:
    """Extract yaw-only quaternion from a full quaternion (w, x, y, z)."""
    w, x, y, z = q
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return euler_z_to_quat(yaw)


def extract_yaw_quat_inv(q: np.ndarray) -> np.ndarray:
    """Extract inverse of yaw-only quaternion from a full quaternion."""
    return quat_conjugate(extract_yaw_quat(q))


def euler_z_to_quat(yaw: float) -> np.ndarray:
    """Convert yaw angle to quaternion (w, x, y, z)."""
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
