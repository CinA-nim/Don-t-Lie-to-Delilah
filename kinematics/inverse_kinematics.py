import numpy as np
from scipy.optimize import least_squares

from .forward_kinematics import (
    JOINT_LIMITS,
    grasp_position,
    fingertip_position,
    finger_direction,
    grasp_transform
)


def inverse_kinematics(
    target,
    q_initial=None,
    direction=None,
    jaw_axis=None,
    tool="grasp",
    tolerance=0.003,
    max_iterations=500,
    attempts=8
):
    target = np.asarray(target, dtype=float)

    if target.shape != (3,):
        raise ValueError("Target must contain x, y, z")

    if q_initial is None:
        q_initial = np.zeros(5)

    q_initial = np.asarray(q_initial, dtype=float)

    lower = JOINT_LIMITS[:, 0]
    upper = JOINT_LIMITS[:, 1]

    q_initial = np.clip(
        q_initial, lower, upper
    )

    position = (
        grasp_position if tool == "grasp"
        else fingertip_position
    )

    if direction is not None:
        direction = np.asarray(direction, dtype=float)
        direction /= np.linalg.norm(direction)

    if jaw_axis is not None:
        jaw_axis = np.asarray(jaw_axis, dtype=float)
        jaw_axis /= np.linalg.norm(jaw_axis)

    def residual(q):
        errors = [position(q) - target]

        if direction is not None:
            errors.append(
                0.06 * (finger_direction(q) - direction)
            )

        if jaw_axis is not None:
            errors.append(
                0.04 * (
                    grasp_transform(q)[:3, 0] - jaw_axis
                )
            )

        errors.append(
            0.0005 * (q - q_initial)
        )

        return np.concatenate(errors)

    rng = np.random.default_rng(42)

    seeds = [
        q_initial,
        np.zeros(5),
        np.radians([0, 40, -40, 80, 90])
    ]

    seeds += [
        rng.uniform(lower, upper)
        for _ in range(max(0, attempts - len(seeds)))
    ]

    best = None

    for seed in seeds[:attempts]:
        result = least_squares(
            residual,
            np.clip(seed, lower, upper),
            bounds=(lower, upper),
            max_nfev=max_iterations,
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10
        )

        q = result.x
        error = np.linalg.norm(position(q) - target)

        direction_error = 0.0
        jaw_error = 0.0

        if direction is not None:
            direction_error = np.degrees(
                np.arccos(np.clip(
                    finger_direction(q) @ direction,
                    -1, 1
                ))
            )

        if jaw_axis is not None:
            jaw_error = np.degrees(
                np.arccos(np.clip(
                    grasp_transform(q)[:3, 0] @ jaw_axis,
                    -1, 1
                ))
            )

        success = (
            error <= tolerance
            and direction_error <= 15
            and jaw_error <= 20
        )

        candidate = {
            "success": success,
            "q": q,
            "q_deg": np.degrees(q),
            "position": position(q),
            "error": error,
            "direction_error_deg": direction_error,
            "jaw_error_deg": jaw_error,
            "iterations": result.nfev,
            "cost": result.cost
        }

        if best is None or result.cost < best["cost"]:
            best = candidate

        if success:
            return candidate

    return best