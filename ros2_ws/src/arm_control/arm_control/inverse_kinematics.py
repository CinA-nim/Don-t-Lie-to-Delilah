
import numpy as np
from scipy.optimize import least_squares

from arm_control.jacobian import (
    calculate_jacobian,
    end_effector_position
)

DOF = 5

# Joint limits in radians
LOWER_LIMITS = np.deg2rad([
    -180, -120, -120, -120, -180
])

UPPER_LIMITS = np.deg2rad([
    180, 120, 120, 120, 180
])

HOME = np.zeros(DOF)

# Position tolerance in meters
TOLERANCE = 0.001


def inverse_kinematics(target, q_initial=None):

    target = np.asarray(target, dtype=float)

    # Validate target coordinates
    if target.shape != (3,) or not np.all(np.isfinite(target)):
        raise ValueError("Target must contain three finite coordinates.")

    if q_initial is None:
        q_initial = HOME.copy()

    q_initial = np.asarray(q_initial, dtype=float)

    # Validate initial joint configuration
    if q_initial.shape != (DOF,) or not np.all(np.isfinite(q_initial)):
        raise ValueError("Initial configuration must contain five finite angles.")

    q_initial = np.clip(
        q_initial,
        LOWER_LIMITS,
        UPPER_LIMITS
    )

    # Position error
    def residual(q):
        return end_effector_position(q) - target

    # Position Jacobian
    def jacobian(q):
        return calculate_jacobian(q)

    # Alternative initial configurations
    initial_guesses = [
        q_initial,
        HOME.copy(),
        np.deg2rad([30, 30, -30, 30, 0]),
        np.deg2rad([-30, 30, -30, 30, 0]),
        np.deg2rad([45, -45, 45, -45, 0]),
        np.deg2rad([-45, -45, 45, -45, 0]),
        np.deg2rad([0, 60, -60, 30, 0]),
        np.deg2rad([0, -60, 60, -30, 0]),
        np.deg2rad([90, 45, -45, 45, 0]),
        np.deg2rad([-90, 45, -45, 45, 0])
    ]

    # Track best solution
    best_q = q_initial.copy()
    best_error = np.inf

    for guess in initial_guesses:

        guess = np.clip(
            guess,
            LOWER_LIMITS,
            UPPER_LIMITS
        )

        # Solve inverse kinematics
        result = least_squares(
            residual,
            guess,
            jac=jacobian,
            bounds=(LOWER_LIMITS, UPPER_LIMITS),
            max_nfev=1000,
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10
        )

        q_solution = result.x

        # Preserve wrist roll for position-only IK
        q_solution[4] = q_initial[4]

        achieved_position = end_effector_position(
            q_solution
        )

        error = np.linalg.norm(
            target - achieved_position
        )

        # Save best result
        if error < best_error:

            best_q = q_solution.copy()
            best_error = error

        # Return first acceptable solution
        if error < TOLERANCE:

            return q_solution, True, error

    # Reject target if all attempts fail
    return best_q, False, best_error


# Test inverse kinematics
if __name__ == "__main__":

    np.set_printoptions(
        precision=6,
        suppress=True
    )

    targets = {
        "Home": [0.19, 0.00, 0.44],
        "Teddy Bear": [0.30, -0.15, 0.15],
        "Smiley Toy": [0.35, 0.00, 0.15],
        "Stress Ball": [0.30, 0.15, 0.15],
        "Stress Ball Lift": [0.30, 0.15, 0.30],
        "Delivery Position": [0.20, 0.25, 0.15],
        "Unreachable Target": [2.00, 2.00, 2.00]
    }

    for name, target in targets.items():

        q, success, error = inverse_kinematics(
            target,
            HOME
        )

        print("\nTarget:", name)

        print("Desired position (m):")
        print(target)

        print("Joint angles (rad):")
        print(q)

        print("Joint angles (deg):")
        print(np.rad2deg(q))

        print("Achieved position (m):")
        print(end_effector_position(q))

        print("Position error (mm):")
        print(error * 1000)

        print("IK successful:", success)
