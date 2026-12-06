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
    base_world_velocity,
    gripper_center_offset,
    grasp_center_position,
    mobile_grasp_center_position,
    sim_forward_kinematics,
    sim_end_effector_position,
    sim_end_effector_orientation,
    sim_mobile_forward_kinematics,
    sim_mobile_end_effector_position,
    sim_mobile_end_effector_orientation
)

ORIENTATION_TOLERANCE = np.deg2rad(2.0)
ORIENTATION_WEIGHT = 0.10


def validate_vector(value, size):
    value = np.asarray(value, dtype=float)

    if value.shape != (size,):
        raise ValueError(f"Expected {size} values.")

    if not np.all(np.isfinite(value)):
        raise ValueError("Invalid vector.")

    return value.copy()


def validate_target(target):
    return validate_vector(target, 3)


def normalize_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def validate_rotation(angle, lower, upper):
    angle = float(angle)

    if not np.isfinite(angle):
        raise ValueError("Invalid wrist rotation.")

    if angle < lower - 1e-9 or angle > upper + 1e-9:
        raise ValueError("Wrist rotation outside joint limits.")

    return float(np.clip(angle, lower, upper))


def validate_gripper_rotation(angle):
    return validate_rotation(
        angle,
        LOWER_LIMITS[4],
        UPPER_LIMITS[4]
    )


def validate_sim_gripper_rotation(angle):
    return validate_rotation(
        angle,
        SIM_LOWER_LIMITS[4],
        SIM_UPPER_LIMITS[4]
    )


def validate_gripper_width(width):
    if width is None:
        return None

    width = float(width)

    gripper_center_offset(width)

    return float(np.clip(
        width,
        GRIPPER_CLOSED_WIDTH,
        GRIPPER_OPEN_WIDTH
    ))


def validate_direction(direction):
    if direction is None:
        return None

    direction = validate_vector(direction, 3)
    magnitude = np.linalg.norm(direction)

    if magnitude < 1e-9:
        raise ValueError("Direction cannot be zero.")

    return direction / magnitude


def validate_orientation(
        approach_direction,
        closing_direction):

    approach_direction = validate_direction(
        approach_direction
    )

    closing_direction = validate_direction(
        closing_direction
    )

    if (
        approach_direction is not None
        and closing_direction is not None
    ):
        dot_product = np.dot(
            approach_direction,
            closing_direction
        )

        if abs(dot_product) > 1e-6:
            raise ValueError(
                "Approach and closing directions "
                "must be perpendicular."
            )

    return approach_direction, closing_direction


def direction_error(actual, desired):
    actual = validate_direction(actual)
    desired = validate_direction(desired)

    cosine = np.clip(
        np.dot(actual, desired),
        -1.0,
        1.0
    )

    return np.arccos(cosine)


def orientation_residual(
        R,
        approach_direction=None,
        closing_direction=None):

    errors = []

    if approach_direction is not None:
        errors.extend(
            ORIENTATION_WEIGHT
            * (R[:, 0] - approach_direction)
        )

    if closing_direction is not None:
        errors.extend(
            ORIENTATION_WEIGHT
            * (R[:, 1] - closing_direction)
        )

    return np.asarray(errors, dtype=float)


def orientation_satisfied(
        R,
        approach_direction=None,
        closing_direction=None):

    if approach_direction is not None:
        error = direction_error(
            R[:, 0],
            approach_direction
        )

        if error > ORIENTATION_TOLERANCE:
            return False

    if closing_direction is not None:
        error = direction_error(
            R[:, 1],
            closing_direction
        )

        if error > ORIENTATION_TOLERANCE:
            return False

    return True


def arm_target_position(q, gripper_width=None):
    if gripper_width is None:
        return end_effector_position(q)

    return grasp_center_position(
        q,
        gripper_width
    )


def mobile_target_position(
        q_base,
        q_arm,
        gripper_width=None):

    if gripper_width is None:
        return mobile_end_effector_position(
            q_base,
            q_arm
        )

    return mobile_grasp_center_position(
        q_base,
        q_arm,
        gripper_width
    )


def numerical_position_jacobian(
        q,
        position_function,
        epsilon=1e-6):

    q = validate_vector(q, 5)

    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Invalid Jacobian step size.")

    J = np.zeros((3, len(q)))

    for i in range(len(q)):
        q_plus = q.copy()
        q_minus = q.copy()

        q_plus[i] += epsilon
        q_minus[i] -= epsilon

        p_plus = position_function(q_plus)
        p_minus = position_function(q_minus)

        J[:, i] = (
            p_plus - p_minus
        ) / (2 * epsilon)

    return J


def position_jacobian(
        q,
        epsilon=1e-6,
        gripper_width=None):

    gripper_width = validate_gripper_width(
        gripper_width
    )

    return numerical_position_jacobian(
        q,
        lambda angles: arm_target_position(
            angles,
            gripper_width
        ),
        epsilon
    )


def sim_position_jacobian(q, epsilon=1e-6):
    return numerical_position_jacobian(
        q,
        sim_end_effector_position,
        epsilon
    )


def generate_arm_guesses(q_initial):
    configurations = [
        [30, 30, -30, 30, 0],
        [-30, 30, -30, 30, 0],
        [45, -45, 45, -45, 0],
        [-45, -45, 45, -45, 0],
        [0, 60, -60, 30, 0],
        [0, -60, 60, -30, 0],
        [90, 45, -45, 45, 0],
        [-90, 45, -45, 45, 0],
        [0, 30, 30, 30, 0],
        [0, -30, -30, -30, 0],
        [180, 30, -30, 30, 0]
    ]

    guesses = [
        q_initial.copy(),
        HOME.copy()
    ]

    for configuration in configurations:
        guesses.append(
            np.deg2rad(configuration)
        )

    return guesses


def generate_sim_arm_guesses(q_initial):
    guesses = [
        q_initial.copy(),
        SIM_HOME.copy()
    ]

    configurations = [
        [30, 30, -30, 30, 0],
        [-30, 30, -30, 30, 0],
        [45, -45, 45, -45, 0],
        [-45, -45, 45, -45, 0],
        [0, 60, -60, 30, 0],
        [0, -60, 60, -30, 0],
        [90, 45, -45, 45, 0],
        [-90, 45, -45, 45, 0],
        [0, 30, 30, 30, 0],
        [0, -30, -30, -30, 0],
        [0, 0, 0, 0, 90],
        [0, 0, 0, 0, -90],
        [30, 20, -30, 15, 45],
        [-30, 20, -30, 15, -45]
    ]

    for configuration in configurations:
        guesses.append(
            np.deg2rad(configuration)
        )

    return [
        np.clip(
            guess,
            SIM_LOWER_LIMITS,
            SIM_UPPER_LIMITS
        )
        for guess in guesses
    ]


def validate_base_bounds(base_bounds):
    if base_bounds is None:
        raise ValueError(
            "Provide base workspace limits."
        )

    base_lower = validate_vector(
        base_bounds[0], 3
    )

    base_upper = validate_vector(
        base_bounds[1], 3
    )

    if np.any(base_lower >= base_upper):
        raise ValueError("Invalid base workspace.")

    return base_lower, base_upper


# Shared numerical IK solver

def solve_inverse_kinematics(
        target,
        q_initial,
        lower_limits,
        upper_limits,
        pose_function,
        initial_guesses,
        gripper_rotation=None,
        approach_direction=None,
        closing_direction=None,
        regularization=0.0,
        prefer_closest=False):

    target = validate_target(target)

    approach_direction, closing_direction = (
        validate_orientation(
            approach_direction,
            closing_direction
        )
    )

    lower_limits = np.asarray(
        lower_limits, dtype=float
    )

    upper_limits = np.asarray(
        upper_limits, dtype=float
    )

    q_initial = validate_vector(
        q_initial,
        len(lower_limits)
    )

    if np.any(lower_limits >= upper_limits):
        raise ValueError(
            "Invalid configuration limits."
        )

    q_initial = np.clip(
        q_initial,
        lower_limits,
        upper_limits
    )

    free_roll = gripper_rotation is None

    if free_roll:
        lower = lower_limits.copy()
        upper = upper_limits.copy()
        active_initial = q_initial.copy()

    else:
        gripper_rotation = validate_rotation(
            gripper_rotation,
            lower_limits[-1],
            upper_limits[-1]
        )

        lower = lower_limits[:-1]
        upper = upper_limits[:-1]
        active_initial = q_initial[:-1].copy()

    def full_configuration(q):
        if free_roll:
            return q.copy()

        return np.concatenate([
            q,
            [gripper_rotation]
        ])

    def residual(q):
        q_full = full_configuration(q)

        position, R = pose_function(q_full)

        position_error = position - target

        rotation_error = orientation_residual(
            R,
            approach_direction,
            closing_direction
        )

        return np.concatenate([
            position_error,
            rotation_error
        ])

    def regularized_residual(q):
        pose_error = residual(q)

        if regularization <= 0:
            return pose_error

        configuration_error = (
            regularization
            * (q - active_initial)
        )

        return np.concatenate([
            pose_error,
            configuration_error
        ])

    def evaluate_solution(q):
        q_full = full_configuration(q)

        position, R = pose_function(q_full)

        error = np.linalg.norm(
            position - target
        )

        orientation_ok = orientation_satisfied(
            R,
            approach_direction,
            closing_direction
        )

        return q_full, error, orientation_ok

    best_q = full_configuration(
        active_initial
    )

    best_error = np.inf
    best_score = np.inf
    best_cost = np.inf

    found_solution = False

    for guess in initial_guesses:
        guess = np.asarray(
            guess, dtype=float
        ).copy()

        if not free_roll:
            guess = guess[:-1]

        guess = np.clip(
            guess,
            lower,
            upper
        )

        result = least_squares(
            regularized_residual,
            guess,
            jac="2-point",
            bounds=(lower, upper),
            max_nfev=1000,
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10
        )

        active_solution = result.x

        q_solution, error, orientation_ok = (
            evaluate_solution(active_solution)
        )

        if (
            regularization > 0
            and (
                error > TOLERANCE
                or not orientation_ok
            )
        ):
            result = least_squares(
                residual,
                active_solution,
                jac="2-point",
                bounds=(lower, upper),
                max_nfev=1000,
                ftol=1e-10,
                xtol=1e-10,
                gtol=1e-10
            )

            active_solution = result.x

            q_solution, error, orientation_ok = (
                evaluate_solution(active_solution)
            )

        score = np.linalg.norm(
            residual(active_solution)
        )

        cost = np.linalg.norm(
            active_solution - active_initial
        )

        if error <= TOLERANCE and orientation_ok:

            if not prefer_closest:
                return q_solution, True, error

            if not found_solution or cost < best_cost:
                best_q = q_solution.copy()
                best_error = error
                best_cost = cost
                found_solution = True

        elif not found_solution and score < best_score:
            best_q = q_solution.copy()
            best_error = error
            best_score = score

    return best_q, found_solution, best_error


# Physical robot IK

def inverse_kinematics(
        target,
        q_initial=None,
        gripper_rotation=None,
        gripper_width=None,
        approach_direction=None,
        closing_direction=None):

    target = validate_target(target)

    gripper_width = validate_gripper_width(
        gripper_width
    )

    if q_initial is None:
        q_initial = HOME.copy()

    q_initial = validate_vector(
        q_initial, DOF
    )

    if (
        gripper_rotation is None
        and closing_direction is None
    ):
        gripper_rotation = q_initial[4]

    if gripper_rotation is not None:
        gripper_rotation = (
            validate_gripper_rotation(
                gripper_rotation
            )
        )

    guesses = generate_arm_guesses(
        q_initial
    )

    if gripper_rotation is None:
        for roll in [-90, 90, 150, -150]:
            guess = q_initial.copy()
            guess[4] = np.deg2rad(roll)
            guesses.append(guess)

    def pose_function(q):
        position = arm_target_position(
            q,
            gripper_width
        )

        R = end_effector_orientation(q)

        return position, R

    return solve_inverse_kinematics(
        target=target,
        q_initial=q_initial,
        lower_limits=LOWER_LIMITS,
        upper_limits=UPPER_LIMITS,
        pose_function=pose_function,
        initial_guesses=guesses,
        gripper_rotation=gripper_rotation,
        approach_direction=approach_direction,
        closing_direction=closing_direction
    )


def base_inverse_kinematics(base_velocity):
    base_velocity = validate_vector(
        base_velocity, 3
    )

    J = wheel_kinematic_matrix()

    return J @ base_velocity


def base_world_inverse_kinematics(
        q_base,
        world_velocity):

    q_base = validate_vector(q_base, 3)

    world_velocity = validate_vector(
        world_velocity, 3
    )

    psi = q_base[2]

    c = np.cos(psi)
    s = np.sin(psi)

    R_inverse = np.array([
        [c, s, 0],
        [-s, c, 0],
        [0, 0, 1]
    ])

    local_velocity = (
        R_inverse @ world_velocity
    )

    return base_inverse_kinematics(
        local_velocity
    )


def mobile_inverse_kinematics(
        target,
        q_initial=None,
        base_bounds=None,
        gripper_rotation=None,
        gripper_width=None,
        approach_direction=None,
        closing_direction=None):

    target = validate_target(target)

    gripper_width = validate_gripper_width(
        gripper_width
    )

    if q_initial is None:
        q_initial = MOBILE_HOME.copy()

    q_initial = validate_vector(
        q_initial,
        MOBILE_DOF
    )

    base_lower, base_upper = (
        validate_base_bounds(base_bounds)
    )

    lower_limits = np.concatenate([
        base_lower,
        LOWER_LIMITS
    ])

    upper_limits = np.concatenate([
        base_upper,
        UPPER_LIMITS
    ])

    if (
        gripper_rotation is None
        and closing_direction is None
    ):
        gripper_rotation = q_initial[7]

    if gripper_rotation is not None:
        gripper_rotation = (
            validate_gripper_rotation(
                gripper_rotation
            )
        )

    arm_guesses = generate_arm_guesses(
        q_initial[3:]
    )

    if gripper_rotation is None:
        for roll in [-90, 90, 150, -150]:
            guess = q_initial[3:].copy()
            guess[4] = np.deg2rad(roll)
            arm_guesses.append(guess)

    guesses = [
        np.concatenate([
            q_initial[:3],
            arm_guess
        ])
        for arm_guess in arm_guesses
    ]

    def pose_function(q):
        q_base = q[:3]
        q_arm = q[3:]

        position = mobile_target_position(
            q_base,
            q_arm,
            gripper_width
        )

        T, _ = mobile_forward_kinematics(
            q_base,
            q_arm
        )

        return position, T[:3, :3]

    return solve_inverse_kinematics(
        target=target,
        q_initial=q_initial,
        lower_limits=lower_limits,
        upper_limits=upper_limits,
        pose_function=pose_function,
        initial_guesses=guesses,
        gripper_rotation=gripper_rotation,
        approach_direction=approach_direction,
        closing_direction=closing_direction,
        regularization=0.001,
        prefer_closest=True
    )


# MuJoCo simulation IK

def sim_inverse_kinematics(
        target,
        q_initial=None,
        gripper_rotation=None,
        approach_direction=None,
        closing_direction=None):

    target = validate_target(target)

    if q_initial is None:
        q_initial = SIM_HOME.copy()

    q_initial = validate_vector(
        q_initial,
        SIM_DOF
    )

    if gripper_rotation is not None:
        gripper_rotation = (
            validate_sim_gripper_rotation(
                gripper_rotation
            )
        )

    guesses = generate_sim_arm_guesses(
        q_initial
    )

    def pose_function(q):
        T, _ = sim_forward_kinematics(q)

        return T[:3, 3], T[:3, :3]

    return solve_inverse_kinematics(
        target=target,
        q_initial=q_initial,
        lower_limits=SIM_LOWER_LIMITS,
        upper_limits=SIM_UPPER_LIMITS,
        pose_function=pose_function,
        initial_guesses=guesses,
        gripper_rotation=gripper_rotation,
        approach_direction=approach_direction,
        closing_direction=closing_direction
    )


def sim_mobile_inverse_kinematics(
        target,
        q_initial=None,
        base_bounds=None,
        gripper_rotation=None,
        approach_direction=None,
        closing_direction=None):

    target = validate_target(target)

    if q_initial is None:
        q_initial = SIM_MOBILE_HOME.copy()

    q_initial = validate_vector(
        q_initial,
        SIM_MOBILE_DOF
    )

    base_lower, base_upper = (
        validate_base_bounds(base_bounds)
    )

    lower_limits = np.concatenate([
        base_lower,
        SIM_LOWER_LIMITS
    ])

    upper_limits = np.concatenate([
        base_upper,
        SIM_UPPER_LIMITS
    ])

    if gripper_rotation is not None:
        gripper_rotation = (
            validate_sim_gripper_rotation(
                gripper_rotation
            )
        )

    arm_guesses = generate_sim_arm_guesses(
        q_initial[3:]
    )

    guesses = [
        np.concatenate([
            q_initial[:3],
            arm_guess
        ])
        for arm_guess in arm_guesses
    ]

    def pose_function(q):
        T, _ = sim_mobile_forward_kinematics(
            q[:3],
            q[3:]
        )

        return T[:3, 3], T[:3, :3]

    return solve_inverse_kinematics(
        target=target,
        q_initial=q_initial,
        lower_limits=lower_limits,
        upper_limits=upper_limits,
        pose_function=pose_function,
        initial_guesses=guesses,
        gripper_rotation=gripper_rotation,
        approach_direction=approach_direction,
        closing_direction=closing_direction,
        regularization=0.001,
        prefer_closest=True
    )


# Numerical tests

def check_ik_result(
        q,
        success,
        error,
        lower,
        upper):

    print("Success:", success)
    print("Position error (m):", error)
    print("Position error (mm):", error * 1000)

    assert success
    assert error <= TOLERANCE

    assert np.all(
        q >= lower - 1e-9
    )

    assert np.all(
        q <= upper + 1e-9
    )


if __name__ == "__main__":

    np.set_printoptions(
        precision=6,
        suppress=True
    )

    q_test = np.deg2rad([
        30, 20, -30, 15, 0
    ])

    q_base_test = np.array([
        0.5, 0.3, np.deg2rad(30)
    ])

    base_bounds = (
        BASE_LOWER_LIMITS,
        BASE_UPPER_LIMITS
    )

    mobile_lower = np.concatenate([
        BASE_LOWER_LIMITS,
        LOWER_LIMITS
    ])

    mobile_upper = np.concatenate([
        BASE_UPPER_LIMITS,
        UPPER_LIMITS
    ])

    print("\nPHYSICAL ROBOT IK TESTS")

    print("\nTEST 1: ARM INVERSE KINEMATICS")

    target = end_effector_position(q_test)

    q, success, error = inverse_kinematics(
        target
    )

    print("Target:", target)
    print("Calculated:", end_effector_position(q))
    print("Angles (deg):", np.rad2deg(q))

    check_ik_result(
        q, success, error,
        LOWER_LIMITS, UPPER_LIMITS
    )

    print("TEST 1 PASSED")

    print("\nTEST 2: WRIST ROTATION")

    q, success, error = inverse_kinematics(
        target,
        gripper_rotation=np.pi / 2
    )

    check_ik_result(
        q, success, error,
        LOWER_LIMITS, UPPER_LIMITS
    )

    assert np.isclose(q[4], np.pi / 2)

    print("TEST 2 PASSED")

    print("\nTEST 3: UNREACHABLE TARGET")

    q, success, error = inverse_kinematics(
        [2.0, 2.0, 2.0]
    )

    print("Success:", success)
    print("Error (m):", error)

    assert not success
    assert error > TOLERANCE

    print("TEST 3 PASSED")

    print("\nTEST 4: WHEEL INVERSE KINEMATICS")

    desired_velocity = np.array([
        0.2, 0.1, 0.3
    ])

    wheels = base_inverse_kinematics(
        desired_velocity
    )

    recovered = base_forward_kinematics(
        wheels
    )

    print("Desired:", desired_velocity)
    print("Wheel velocities:", wheels)
    print("Recovered:", recovered)

    assert np.allclose(
        desired_velocity,
        recovered
    )

    print("TEST 4 PASSED")

    print("\nTEST 5: WORLD VELOCITY")

    wheels = base_world_inverse_kinematics(
        q_base_test,
        desired_velocity
    )

    recovered = base_world_velocity(
        q_base_test,
        wheels
    )

    print("Recovered:", recovered)

    assert np.allclose(
        desired_velocity,
        recovered
    )

    print("TEST 5 PASSED")

    print("\nTEST 6: MOBILE IK")

    target = mobile_end_effector_position(
        q_base_test,
        q_test
    )

    q, success, error = mobile_inverse_kinematics(
        target,
        base_bounds=base_bounds,
        gripper_rotation=np.pi / 2
    )

    print("Target:", target)
    print("Base:", q[:3])
    print("Arm angles (deg):", np.rad2deg(q[3:]))

    check_ik_result(
        q, success, error,
        mobile_lower, mobile_upper
    )

    print("TEST 6 PASSED")

    print("\nTEST 7: PHYSICAL WRIST LIMITS")

    try:
        inverse_kinematics(
            end_effector_position(HOME),
            gripper_rotation=2 * np.pi
        )

    except ValueError:
        print("Invalid wrist rotation rejected.")

    else:
        raise AssertionError(
            "Wrist limit validation failed."
        )

    print("TEST 7 PASSED")

    print("\nTEST 8: GRASP CENTER IK")

    width = 0.040

    target = grasp_center_position(
        q_test,
        width
    )

    q, success, error = inverse_kinematics(
        target,
        gripper_width=width
    )

    print("Target:", target)
    print("Calculated:", grasp_center_position(q, width))

    check_ik_result(
        q, success, error,
        LOWER_LIMITS, UPPER_LIMITS
    )

    print("TEST 8 PASSED")

    print("\nTEST 9: HORIZONTAL APPROACH")

    q_side = np.deg2rad([
        30, 20, -30, 10, 0
    ])

    target = grasp_center_position(
        q_side,
        0.023
    )

    R_desired = end_effector_orientation(
        q_side
    )

    approach = R_desired[:, 0]
    closing = R_desired[:, 1]

    q, success, error = inverse_kinematics(
        target,
        gripper_width=0.023,
        approach_direction=approach,
        closing_direction=closing
    )

    R_actual = end_effector_orientation(q)

    check_ik_result(
        q, success, error,
        LOWER_LIMITS, UPPER_LIMITS
    )

    assert orientation_satisfied(
        R_actual,
        approach,
        closing
    )

    print("TEST 9 PASSED")

    print("\nTEST 10: DOWNWARD APPROACH")

    q_down = np.deg2rad([
        0, 30, 30, 30, 0
    ])

    target = grasp_center_position(
        q_down,
        0.030
    )

    approach = np.array([0., 0., -1.])
    closing = np.array([0., 1., 0.])

    q, success, error = inverse_kinematics(
        target,
        gripper_width=0.030,
        approach_direction=approach,
        closing_direction=closing
    )

    check_ik_result(
        q, success, error,
        LOWER_LIMITS, UPPER_LIMITS
    )

    assert orientation_satisfied(
        end_effector_orientation(q),
        approach,
        closing
    )

    print("TEST 10 PASSED")

    print("\nTEST 11: MOBILE GRASP CENTER")

    width = 0.043

    target = mobile_grasp_center_position(
        q_base_test,
        q_test,
        width
    )

    q, success, error = mobile_inverse_kinematics(
        target,
        base_bounds=base_bounds,
        gripper_width=width
    )

    check_ik_result(
        q, success, error,
        mobile_lower, mobile_upper
    )

    print("TEST 11 PASSED")

    print("\nTEST 12: MOBILE GRASP ORIENTATION")

    width = 0.040

    target = mobile_grasp_center_position(
        q_base_test,
        q_side,
        width
    )

    T_desired, _ = mobile_forward_kinematics(
        q_base_test,
        q_side
    )

    approach = T_desired[:3, 0]
    closing = T_desired[:3, 1]

    q, success, error = mobile_inverse_kinematics(
        target,
        base_bounds=base_bounds,
        gripper_width=width,
        approach_direction=approach,
        closing_direction=closing
    )

    T_actual, _ = mobile_forward_kinematics(
        q[:3],
        q[3:]
    )

    check_ik_result(
        q, success, error,
        mobile_lower, mobile_upper
    )

    assert orientation_satisfied(
        T_actual[:3, :3],
        approach,
        closing
    )

    print("TEST 12 PASSED")

    print("\nALL 12 PHYSICAL IK TESTS PASSED")

    print("\nMUJOCO SIMULATION IK TESTS")

    configurations = [
        [0, 0, 0, 0, 0],
        [45, 0, 0, 0, 0],
        [0, 30, -30, 30, 0],
        [30, 20, -30, 15, 45]
    ]

    test_names = [
        "SIMULATION HOME IK",
        "SIMULATION SHOULDER PAN",
        "SIMULATION ARM IK",
        "COMBINED CONFIGURATION"
    ]

    for i, configuration in enumerate(
            configurations, 13):

        print(
            f"\nTEST {i}: "
            f"{test_names[i - 13]}"
        )

        q_test_sim = np.deg2rad(
            configuration
        )

        target = sim_end_effector_position(
            q_test_sim
        )

        q, success, error = sim_inverse_kinematics(
            target
        )

        print("Target:", target)

        print(
            "Calculated:",
            sim_end_effector_position(q)
        )

        print("Angles (deg):", np.rad2deg(q))

        check_ik_result(
            q, success, error,
            SIM_LOWER_LIMITS,
            SIM_UPPER_LIMITS
        )

        print(f"TEST {i} PASSED")

    print("\nTEST 17: SIMULATION WRIST ROTATION")

    q_roll = np.deg2rad([
        30, 20, -30, 15, 90
    ])

    target = sim_end_effector_position(
        q_roll
    )

    q, success, error = sim_inverse_kinematics(
        target,
        gripper_rotation=np.pi / 2
    )

    check_ik_result(
        q, success, error,
        SIM_LOWER_LIMITS,
        SIM_UPPER_LIMITS
    )

    assert np.isclose(q[4], np.pi / 2)

    print("TEST 17 PASSED")

    print("\nTEST 18: SIMULATION APPROACH DIRECTION")

    q_orientation = np.deg2rad([
        30, 20, -30, 15, 45
    ])

    T_desired, _ = sim_forward_kinematics(
        q_orientation
    )

    target = T_desired[:3, 3]
    approach = T_desired[:3, 0]

    q, success, error = sim_inverse_kinematics(
        target,
        approach_direction=approach
    )

    R_actual = sim_end_effector_orientation(q)

    approach_error = direction_error(
        R_actual[:, 0],
        approach
    )

    print(
        "Approach error (deg):",
        np.rad2deg(approach_error)
    )

    check_ik_result(
        q, success, error,
        SIM_LOWER_LIMITS,
        SIM_UPPER_LIMITS
    )

    assert approach_error <= ORIENTATION_TOLERANCE

    print("TEST 18 PASSED")

    print("\nTEST 19: SIMULATION UNREACHABLE TARGET")

    q, success, error = sim_inverse_kinematics(
        [2.0, 2.0, 2.0]
    )

    print("Success:", success)
    print("Error (m):", error)

    assert not success
    assert error > TOLERANCE

    print("TEST 19 PASSED")

    print("\nTEST 20: SIMULATION MOBILE IK")

    q_arm_sim = np.deg2rad([
        30, 20, -30, 15, 45
    ])

    target = sim_mobile_end_effector_position(
        q_base_test,
        q_arm_sim
    )

    q, success, error = (
        sim_mobile_inverse_kinematics(
            target,
            base_bounds=base_bounds
        )
    )

    calculated = sim_mobile_end_effector_position(
        q[:3],
        q[3:]
    )

    sim_mobile_lower = np.concatenate([
        BASE_LOWER_LIMITS,
        SIM_LOWER_LIMITS
    ])

    sim_mobile_upper = np.concatenate([
        BASE_UPPER_LIMITS,
        SIM_UPPER_LIMITS
    ])

    print("Target:", target)
    print("Calculated:", calculated)
    print("Base position:", q[:2])
    print("Base heading (deg):", np.rad2deg(q[2]))
    print("Arm angles (deg):", np.rad2deg(q[3:]))

    check_ik_result(
        q, success, error,
        sim_mobile_lower,
        sim_mobile_upper
    )

    print("TEST 20 PASSED")

    print("\nTEST 21: SIMULATION WRIST LIMITS")

    try:
        sim_inverse_kinematics(
            sim_end_effector_position(SIM_HOME),
            gripper_rotation=2 * np.pi
        )

    except ValueError:
        print("Invalid simulation wrist rotation rejected.")

    else:
        raise AssertionError(
            "Simulation wrist limit validation failed."
        )

    print("TEST 21 PASSED")

    print("\nALL 9 SIMULATION IK TESTS PASSED")
    print("ALL 21 NUMERICAL IK TESTS PASSED")
    print("Live MuJoCo IK validation still pending.")