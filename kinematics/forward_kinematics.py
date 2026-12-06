from pathlib import Path

import numpy as np
import yaml

from .transformations import (
    joint_transform,
    homogeneous_transform,
    transform_point
)


ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "config/robot_parameters.yaml") as f:
    PARAMS = yaml.safe_load(f)

JOINT_POINTS = np.array(
    PARAMS["joint_points"], dtype=float
)

JOINT_AXES = np.array(
    PARAMS["joint_axes"], dtype=float
)

JOINT_AXES /= np.linalg.norm(
    JOINT_AXES, axis=1, keepdims=True
)

JOINT_LIMITS = np.radians(
    PARAMS["joint_limits_deg"]
)

HOME_FINGERTIP = np.array(
    PARAMS["home_fingertip"], dtype=float
)

theta = np.radians(15.0)

c = np.cos(theta)
s = np.sin(theta)

HOME_ROTATION = np.array([
    [-s,  0.0, c],
    [0.0, -1.0, 0.0],
    [ c,  0.0, s]
])

HOME_DIRECTION = HOME_ROTATION[:, 2].copy()

TCP_OFFSET = np.array(
    PARAMS["tcp_offset"], dtype=float
)

HOME_TCP = (
    HOME_FINGERTIP
    + HOME_ROTATION @ TCP_OFFSET
)

M = homogeneous_transform(
    HOME_ROTATION,
    HOME_FINGERTIP
)


def forward_kinematics(q):
    q = np.asarray(q, dtype=float)

    if q.shape != (5,):
        raise ValueError("Expected five joint angles")

    T = np.eye(4)

    for axis, point, theta in zip(
        JOINT_AXES, JOINT_POINTS, q
    ):
        T = T @ joint_transform(
            axis, point, theta
        )

    return T @ M


def fingertip_position(q):
    return forward_kinematics(q)[:3, 3]


def finger_direction(q):
    return forward_kinematics(q)[:3, 2]


def joint_frames(q):
    q = np.asarray(q, dtype=float)

    T = np.eye(4)
    frames = []

    for axis, point, theta in zip(
        JOINT_AXES, JOINT_POINTS, q
    ):
        position = transform_point(T, point)

        T = T @ joint_transform(
            axis, point, theta
        )

        frames.append(
            homogeneous_transform(
                T[:3, :3],
                position
            )
        )

    return frames


def joint_positions(q):
    positions = [
        T[:3, 3] for T in joint_frames(q)
    ]

    positions.append(fingertip_position(q))

    return np.array(positions)


def grasp_transform(q):
    T = forward_kinematics(q)

    result = T.copy()

    result[:3, 3] += (
        T[:3, :3] @ TCP_OFFSET
    )

    return result


def grasp_position(q):
    return grasp_transform(q)[:3, 3]


def within_joint_limits(q):
    q = np.asarray(q, dtype=float)

    if q.shape != (5,):
        return False

    return bool(
        np.all(np.isfinite(q))
        and np.all(q >= JOINT_LIMITS[:, 0])
        and np.all(q <= JOINT_LIMITS[:, 1])
    )