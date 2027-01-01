"""Active rotations and Cartesian laboratory fields."""

import numpy as np
from scipy.spatial.transform import Rotation

__all__ = ["field_in_plane", "rotation_matrix"]


def field_in_plane(magnitude, angle, plane="zx"):
    """Rotate a magnetic field within a Cartesian plane.

    Parameters
    ----------
    magnitude : float
        Field magnitude in T.
    angle : float
        Angle in degrees measured from the first axis toward the second.
    plane : str, optional
        Two distinct axes in order. With 'zx', Bz = B cos θ and Bx = B sin
        θ.

    Returns
    -------
    ndarray
        Field (Bx, By, Bz) in T.
    """
    if len(plane) != 2 or len(set(plane)) != 2 or any(c not in "xyz" for c in plane):
        raise ValueError("Choose two distinct axes from xyz")
    theta = np.deg2rad(angle)
    field = np.zeros(3)
    field[["xyz".index(c) for c in plane]] = magnitude * np.array(
        [np.cos(theta), np.sin(theta)]
    )
    return field


def rotation_matrix(axis, angle):
    """Construct a right-handed active rotation.

    Parameters
    ----------
    axis : str or array_like
        Axis 'x', 'y', 'z' or a nonzero direction vector.
    angle : float
        Rotation angle in degrees.

    Returns
    -------
    ndarray
        Matrix R of shape (3, 3). Rotate a vector with ``R @ v`` and a
        tensor with ``R @ K @ R.T``.
    """
    if isinstance(axis, str):
        axis = np.eye(3)[("x", "y", "z").index(axis)]
    axis = np.asarray(axis, float)
    if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) == 0:
        raise ValueError("Expected a finite nonzero 3-vector")
    return Rotation.from_rotvec(
        axis / np.linalg.norm(axis) * np.deg2rad(angle)
    ).as_matrix()
