import numpy as np

from .forward_kinematics import (
    JOINT_POINTS,
    JOINT_AXES,
    fingertip_position,
    grasp_position
)

from .transformations import (
    joint_transform,
    transform_point
)


def jacobian(q, tool="grasp"):
    q = np.asarray(q, dtype=float)

    if tool == "grasp":
        p = grasp_position(q)
    elif tool == "fingertip":
        p = fingertip_position(q)
    else:
        raise ValueError("Unknown tool")

    J = np.zeros((6, 5))
    T = np.eye(4)

    for i in range(5):
        axis = T[:3, :3] @ JOINT_AXES[i]

        point = transform_point(
            T, JOINT_POINTS[i]
        )

        J[:3, i] = np.cross(axis, p - point)
        J[3:, i] = axis

        T = T @ joint_transform(
            JOINT_AXES[i],
            JOINT_POINTS[i],
            q[i]
        )

    return J


def position_jacobian(q, tool="grasp"):
    return jacobian(q, tool)[:3]


def numerical_jacobian(q, tool="grasp", h=1e-6):
    q = np.asarray(q, dtype=float)

    position = (
        grasp_position if tool == "grasp"
        else fingertip_position
    )

    J = np.zeros((3, 5))

    for i in range(5):
        dq = np.zeros(5)
        dq[i] = h

        J[:, i] = (
            position(q + dq)
            - position(q - dq)
        ) / (2 * h)

    return J


def manipulability(q):
    J = position_jacobian(q)

    return np.sqrt(
        max(0.0, np.linalg.det(J @ J.T))
    )