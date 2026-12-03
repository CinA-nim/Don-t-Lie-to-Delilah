import numpy as np
from scipy.optimize import least_squares

from .robot_parameters import *

from .forward_kinematics import (
    forward_kinematics,
    end_effector_position,
    end_effector_orientation,
    mobile_end_effector_position,
    mobile_forward_kinematics,
    wheel_kinematic_matrix,
    base_forward_kinematics,
    base_world_velocity
)


# Validate target position
def validate_target(target):

    target = np.asarray(target, dtype=float)

    if target.shape != (3,):
        raise ValueError("Expected target [x, y, z].")

    if not np.all(np.isfinite(target)):
        raise ValueError("Invalid target position.")

    return target


# Normalize angle to [-pi, pi)
def normalize_angle(angle):

    return (angle + np.pi) % (2 * np.pi) - np.pi


# Validate gripper rotation
def validate_gripper_rotation(angle):

    if not np.isfinite(angle):
        raise ValueError("Invalid gripper rotation.")

    return normalize_angle(angle)


# Numerical position Jacobian
def position_jacobian(q, epsilon=1e-6):

    q = np.asarray(q, dtype=float)

    J = np.zeros((3, DOF))

    for i in range(DOF):

        q_plus = q.copy()
        q_minus = q.copy()

        q_plus[i] += epsilon
        q_minus[i] -= epsilon

        p_plus = end_effector_position(q_plus)
        p_minus = end_effector_position(q_minus)

        J[:, i] = (
            p_plus - p_minus
        ) / (2 * epsilon)

    return J


# Arm inverse kinematics
def inverse_kinematics(
        target,
        q_initial=None,
        gripper_rotation=None):

    target = validate_target(target)

    if q_initial is None:
        q_initial = HOME.copy()

    q_initial = np.asarray(
        q_initial, dtype=float
    ).copy()

    if q_initial.shape != (DOF,):
        raise ValueError("Five joint angles are required.")

    if not np.all(np.isfinite(q_initial)):
        raise ValueError("Invalid initial joint angles.")

    # Preserve current gripper rotation unless specified
    if gripper_rotation is None:
        gripper_rotation = q_initial[4]

    gripper_rotation = validate_gripper_rotation(
        gripper_rotation
    )

    # Limits for first four positioning joints
    lower = LOWER_LIMITS[:4]
    upper = UPPER_LIMITS[:4]

    q_initial = np.clip(
        q_initial[:4],
        lower,
        upper
    )

    # Combine positioning joints with gripper rotation
    def full_configuration(q):

        return np.concatenate([
            q,
            [gripper_rotation]
        ])

    # Position error
    def residual(q):

        q_full = full_configuration(q)

        return end_effector_position(q_full) - target

    # Position Jacobian for first four joints
    def jacobian(q):

        q_full = full_configuration(q)

        return position_jacobian(q_full)[:, :4]

    # Multiple initial guesses
    initial_guesses = [
        q_initial,
        HOME[:4].copy(),

        np.deg2rad([30, 30, -30, 30]),
        np.deg2rad([-30, 30, -30, 30]),

        np.deg2rad([45, -45, 45, -45]),
        np.deg2rad([-45, -45, 45, -45]),

        np.deg2rad([0, 60, -60, 30]),
        np.deg2rad([0, -60, 60, -30]),

        np.deg2rad([90, 45, -45, 45]),
        np.deg2rad([-90, 45, -45, 45])
    ]

    best_q = full_configuration(q_initial)
    best_error = np.inf

    # Solve inverse kinematics
    for guess in initial_guesses:

        guess = np.clip(
            guess,
            lower,
            upper
        )

        result = least_squares(
            residual,
            guess,
            jac=jacobian,
            bounds=(lower, upper),
            max_nfev=1000,
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10
        )

        q_solution = full_configuration(
            result.x
        )

        actual_position = end_effector_position(
            q_solution
        )

        error = np.linalg.norm(
            actual_position - target
        )

        # Save best solution
        if error < best_error:

            best_error = error
            best_q = q_solution.copy()

        # Return successful solution
        if error <= TOLERANCE:

            return q_solution, True, error

    return best_q, False, best_error


# Omnidirectional base inverse kinematics
def base_inverse_kinematics(base_velocity):

    base_velocity = np.asarray(
        base_velocity, dtype=float
    )

    if base_velocity.shape != (3,):
        raise ValueError("Expected [vx, vy, omega].")

    if not np.all(np.isfinite(base_velocity)):
        raise ValueError("Invalid base velocity.")

    J = wheel_kinematic_matrix()

    # Calculate individual wheel velocities
    wheel_velocities = J @ base_velocity

    return wheel_velocities


# World-frame velocity to wheel velocities
def base_world_inverse_kinematics(
        q_base,
        world_velocity):

    q_base = np.asarray(q_base, dtype=float)

    world_velocity = np.asarray(
        world_velocity, dtype=float
    )

    if q_base.shape != (3,):
        raise ValueError("Invalid base configuration.")

    if world_velocity.shape != (3,):
        raise ValueError("Invalid world velocity.")

    if not np.all(np.isfinite(q_base)):
        raise ValueError("Invalid base configuration.")

    if not np.all(np.isfinite(world_velocity)):
        raise ValueError("Invalid world velocity.")

    psi = q_base[2]

    c = np.cos(psi)
    s = np.sin(psi)

    # World velocity to local base velocity
    R_inverse = np.array([
        [c,  s, 0],
        [-s, c, 0],
        [0,  0, 1]
    ])

    local_velocity = R_inverse @ world_velocity

    return base_inverse_kinematics(
        local_velocity
    )


# Complete mobile manipulator inverse kinematics
def mobile_inverse_kinematics(
        target,
        q_initial=None,
        base_bounds=None,
        gripper_rotation=None):

    target = validate_target(target)

    if q_initial is None:
        q_initial = MOBILE_HOME.copy()

    q_initial = np.asarray(
        q_initial, dtype=float
    ).copy()

    if q_initial.shape != (MOBILE_DOF,):
        raise ValueError(
            "Eight configuration variables are required."
        )

    if not np.all(np.isfinite(q_initial)):
        raise ValueError("Invalid initial configuration.")

    # Preserve current gripper rotation unless specified
    if gripper_rotation is None:
        gripper_rotation = q_initial[7]

    gripper_rotation = validate_gripper_rotation(
        gripper_rotation
    )

    # Require base workspace limits
    if base_bounds is None:
        raise ValueError("Provide base workspace limits.")

    base_lower = np.asarray(
        base_bounds[0], dtype=float
    )

    base_upper = np.asarray(
        base_bounds[1], dtype=float
    )

    if base_lower.shape != (3,):
        raise ValueError("Invalid lower base limits.")

    if base_upper.shape != (3,):
        raise ValueError("Invalid upper base limits.")

    if not np.all(np.isfinite(base_lower)):
        raise ValueError("Invalid lower base limits.")

    if not np.all(np.isfinite(base_upper)):
        raise ValueError("Invalid upper base limits.")

    if np.any(base_lower >= base_upper):
        raise ValueError("Invalid base workspace.")

    # Limits for base and first four arm joints
    lower_limits = np.concatenate([
        base_lower,
        LOWER_LIMITS[:4]
    ])

    upper_limits = np.concatenate([
        base_upper,
        UPPER_LIMITS[:4]
    ])

    q_initial = np.clip(
        q_initial[:7],
        lower_limits,
        upper_limits
    )

    # Add gripper rotation to complete configuration
    def full_configuration(q):

        return np.concatenate([
            q,
            [gripper_rotation]
        ])

    # Position error
    def residual(q):

        q_full = full_configuration(q)

        q_base = q_full[:3]
        q_arm = q_full[3:]

        actual_position = (
            mobile_end_effector_position(
                q_base,
                q_arm
            )
        )

        return actual_position - target

    # Penalize unnecessary configuration changes
    def regularized_residual(q):

        position_error = residual(q)

        configuration_error = (
            0.001 * (q - q_initial)
        )

        return np.concatenate([
            position_error,
            configuration_error
        ])

    # Multiple initial arm configurations
    arm_guesses = [
        q_initial[3:],
        HOME[:4].copy(),

        np.deg2rad([30, 30, -30, 30]),
        np.deg2rad([-30, 30, -30, 30]),

        np.deg2rad([0, 60, -60, 30]),
        np.deg2rad([0, -60, 60, -30]),

        np.deg2rad([90, 45, -45, 45]),
        np.deg2rad([-90, 45, -45, 45])
    ]

    best_q = full_configuration(q_initial)

    best_error = np.inf
    best_cost = np.inf

    found_solution = False

    # Solve combined inverse kinematics
    for arm_guess in arm_guesses:

        guess = np.concatenate([
            q_initial[:3],
            arm_guess
        ])

        guess = np.clip(
            guess,
            lower_limits,
            upper_limits
        )

        result = least_squares(
            regularized_residual,
            guess,
            bounds=(
                lower_limits,
                upper_limits
            ),
            max_nfev=2000,
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10
        )

        q_solution = result.x

        error = np.linalg.norm(
            residual(q_solution)
        )

        # Refine position if necessary
        if error > TOLERANCE:

            result = least_squares(
                residual,
                q_solution,
                bounds=(
                    lower_limits,
                    upper_limits
                ),
                max_nfev=2000,
                ftol=1e-10,
                xtol=1e-10,
                gtol=1e-10
            )

            q_solution = result.x

            error = np.linalg.norm(
                residual(q_solution)
            )

        # Configuration change cost
        cost = np.linalg.norm(
            q_solution - q_initial
        )

        # Select closest successful configuration
        if error <= TOLERANCE:

            if not found_solution or cost < best_cost:

                best_q = full_configuration(q_solution)

                best_error = error
                best_cost = cost

                found_solution = True

        # Save best unsuccessful solution
        elif not found_solution and error < best_error:

            best_q = full_configuration(q_solution)

            best_error = error

    return best_q, found_solution, best_error


# Test inverse kinematics
if __name__ == "__main__":

    np.set_printoptions(
        precision=6,
        suppress=True
    )

    # Test 1: Arm inverse kinematics
    print("\nTEST 1: ARM INVERSE KINEMATICS")

    q_test = np.deg2rad([
        30,
        20,
        -30,
        15,
        0
    ])

    target = end_effector_position(q_test)

    q_solution, success, error = (
        inverse_kinematics(target)
    )

    print("\nTarget position:")
    print(target)

    print("\nCalculated joint angles (degrees):")
    print(np.rad2deg(q_solution))

    print("\nCalculated end-effector position:")
    print(end_effector_position(q_solution))

    print("\nPosition error (mm):")
    print(error * 1000)

    print("\nSuccess:")
    print(success)

    assert success

    # Test 2: Desired gripper rotation
    print("\nTEST 2: GRIPPER ROTATION")

    q_solution, success, error = (
        inverse_kinematics(
            target,
            gripper_rotation=np.deg2rad(90)
        )
    )

    print("\nCalculated joint angles (degrees):")
    print(np.rad2deg(q_solution))

    print("\nGripper rotation (degrees):")
    print(np.rad2deg(q_solution[4]))

    print("\nGripper orientation:")
    print(end_effector_orientation(q_solution))

    print("\nPosition error (mm):")
    print(error * 1000)

    assert success

    assert np.isclose(
        q_solution[4],
        np.pi / 2
    )

    # Test 3: Unreachable arm target
    print("\nTEST 3: UNREACHABLE TARGET")

    unreachable_target = np.array([
        2.0,
        2.0,
        2.0
    ])

    q_solution, success, error = (
        inverse_kinematics(unreachable_target)
    )

    print("\nSuccess:")
    print(success)

    print("\nPosition error (mm):")
    print(error * 1000)

    assert not success

    # Test 4: Wheel inverse kinematics
    print("\nTEST 4: WHEEL INVERSE KINEMATICS")

    desired_velocity = np.array([
        0.2,
        0.1,
        0.3
    ])

    wheel_velocities = base_inverse_kinematics(
        desired_velocity
    )

    recovered_velocity = base_forward_kinematics(
        wheel_velocities
    )

    print("\nDesired base velocity:")
    print(desired_velocity)

    print("\nWheel velocities (rad/s):")
    print(wheel_velocities)

    print("\nRecovered base velocity:")
    print(recovered_velocity)

    assert np.allclose(
        desired_velocity,
        recovered_velocity
    )

    # Test 5: World-frame inverse kinematics
    print("\nTEST 5: WORLD VELOCITY")

    q_base_test = np.array([
        0.5,
        0.3,
        np.deg2rad(30)
    ])

    desired_world_velocity = np.array([
        0.2,
        0.1,
        0.3
    ])

    wheel_velocities = (
        base_world_inverse_kinematics(
            q_base_test,
            desired_world_velocity
        )
    )

    recovered_world_velocity = (
        base_world_velocity(
            q_base_test,
            wheel_velocities
        )
    )

    print("\nWheel velocities:")
    print(wheel_velocities)

    print("\nRecovered world velocity:")
    print(recovered_world_velocity)

    assert np.allclose(
        desired_world_velocity,
        recovered_world_velocity
    )

    # Test 6: Complete mobile inverse kinematics
    print("\nTEST 6: MOBILE INVERSE KINEMATICS")

    target = mobile_end_effector_position(
        q_base_test,
        q_test
    )

    # Example base workspace limits
    base_bounds = (
        np.array([-1.0, -1.0, -np.pi]),
        np.array([1.0, 1.0, np.pi])
    )

    q_solution, success, error = (
        mobile_inverse_kinematics(
            target,
            base_bounds=base_bounds,
            gripper_rotation=np.deg2rad(90)
        )
    )

    q_base = q_solution[:3]
    q_arm = q_solution[3:]

    print("\nTarget world position:")
    print(target)

    print("\nCalculated base position:")
    print(q_base[:2])

    print("\nCalculated base heading (degrees):")
    print(np.rad2deg(q_base[2]))

    print("\nCalculated arm angles (degrees):")
    print(np.rad2deg(q_arm))

    print("\nCalculated gripper world position:")
    print(mobile_end_effector_position(
        q_base,
        q_arm
    ))

    print("\nPosition error (mm):")
    print(error * 1000)

    print("\nSuccess:")
    print(success)

    assert success

    print("\nAll inverse kinematics tests passed.")