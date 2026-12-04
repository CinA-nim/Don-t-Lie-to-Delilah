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
    mobile_grasp_center_position
)


# Orientation solver settings
ORIENTATION_TOLERANCE = np.deg2rad(2.0)
ORIENTATION_WEIGHT = 0.10


# Validate target position
def validate_target(target):

    target = np.asarray(target, dtype=float)

    if target.shape != (3,):
        raise ValueError("Expected target [x, y, z].")

    if not np.all(np.isfinite(target)):
        raise ValueError("Invalid target position.")

    return target


# Normalize unrestricted angles
def normalize_angle(angle):

    return (angle + np.pi) % (2 * np.pi) - np.pi


# Validate physical wrist rotation
def validate_gripper_rotation(angle):

    angle = float(angle)

    if not np.isfinite(angle):
        raise ValueError("Invalid gripper rotation.")

    if angle < LOWER_LIMITS[4] - 1e-9:
        raise ValueError("Gripper rotation below lower limit.")

    if angle > UPPER_LIMITS[4] + 1e-9:
        raise ValueError("Gripper rotation above upper limit.")

    return float(np.clip(
        angle,
        LOWER_LIMITS[4],
        UPPER_LIMITS[4]
    ))


# Validate gripper opening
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


# Validate and normalize a direction vector
def validate_direction(direction):

    if direction is None:
        return None

    direction = np.asarray(
        direction,
        dtype=float
    )

    if direction.shape != (3,):
        raise ValueError("Expected direction [x, y, z].")

    if not np.all(np.isfinite(direction)):
        raise ValueError("Invalid direction vector.")

    magnitude = np.linalg.norm(direction)

    if magnitude < 1e-9:
        raise ValueError("Direction cannot be zero.")

    return direction / magnitude


# Validate desired approach and closing directions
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


# Calculate angle between two directions
def direction_error(actual, desired):

    actual = validate_direction(actual)
    desired = validate_direction(desired)

    cosine = np.clip(
        np.dot(actual, desired),
        -1.0,
        1.0
    )

    return np.arccos(cosine)


# Calculate orientation residual
def orientation_residual(
        R,
        approach_direction=None,
        closing_direction=None):

    errors = []

    # Local X-axis is the gripper approach axis
    if approach_direction is not None:

        errors.extend(
            ORIENTATION_WEIGHT
            * (R[:, 0] - approach_direction)
        )

    # Local Y-axis is the finger closing axis
    if closing_direction is not None:

        errors.extend(
            ORIENTATION_WEIGHT
            * (R[:, 1] - closing_direction)
        )

    return np.asarray(errors, dtype=float)


# Verify orientation accuracy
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


# Select reference position or grasp center
def arm_target_position(q, gripper_width=None):

    if gripper_width is None:

        return end_effector_position(q)

    return grasp_center_position(
        q,
        gripper_width
    )


# Select mobile reference position or grasp center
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


# Numerical position Jacobian
def position_jacobian(
        q,
        epsilon=1e-6,
        gripper_width=None):

    q = np.asarray(q, dtype=float)

    if q.shape != (DOF,):
        raise ValueError("Five joint angles are required.")

    if not np.all(np.isfinite(q)):
        raise ValueError("Invalid joint angles.")

    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Invalid Jacobian step size.")

    gripper_width = validate_gripper_width(
        gripper_width
    )

    J = np.zeros((3, DOF))

    for i in range(DOF):

        q_plus = q.copy()
        q_minus = q.copy()

        q_plus[i] += epsilon
        q_minus[i] -= epsilon

        p_plus = arm_target_position(
            q_plus,
            gripper_width
        )

        p_minus = arm_target_position(
            q_minus,
            gripper_width
        )

        J[:, i] = (
            p_plus - p_minus
        ) / (2 * epsilon)

    return J


# Generate initial arm configurations
def generate_arm_guesses(q_initial):

    return [
        q_initial.copy(),
        HOME.copy(),

        np.deg2rad([30, 30, -30, 30, 0]),
        np.deg2rad([-30, 30, -30, 30, 0]),

        np.deg2rad([45, -45, 45, -45, 0]),
        np.deg2rad([-45, -45, 45, -45, 0]),

        np.deg2rad([0, 60, -60, 30, 0]),
        np.deg2rad([0, -60, 60, -30, 0]),

        np.deg2rad([90, 45, -45, 45, 0]),
        np.deg2rad([-90, 45, -45, 45, 0]),

        np.deg2rad([0, 30, 30, 30, 0]),
        np.deg2rad([0, -30, -30, -30, 0]),

        np.deg2rad([180, 30, -30, 30, 0])
    ]


# Arm inverse kinematics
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

    approach_direction, closing_direction = (
        validate_orientation(
            approach_direction,
            closing_direction
        )
    )

    if q_initial is None:
        q_initial = HOME.copy()

    q_initial = np.asarray(
        q_initial,
        dtype=float
    ).copy()

    if q_initial.shape != (DOF,):
        raise ValueError("Five joint angles are required.")

    if not np.all(np.isfinite(q_initial)):
        raise ValueError("Invalid initial joint angles.")

    has_orientation = (
        approach_direction is not None
        or closing_direction is not None
    )

    # Allow wrist roll optimization when closing
    # direction is specified without a fixed roll
    free_roll = (
        gripper_rotation is None
        and closing_direction is not None
    )

    if not free_roll:

        if gripper_rotation is None:
            gripper_rotation = q_initial[4]

        gripper_rotation = validate_gripper_rotation(
            gripper_rotation
        )

    q_initial = np.clip(
        q_initial,
        LOWER_LIMITS,
        UPPER_LIMITS
    )

    if free_roll:

        lower = LOWER_LIMITS.copy()
        upper = UPPER_LIMITS.copy()

        active_initial = q_initial.copy()

    else:

        lower = LOWER_LIMITS[:4]
        upper = UPPER_LIMITS[:4]

        active_initial = q_initial[:4].copy()

    # Reconstruct the full arm configuration
    def full_configuration(q):

        if free_roll:
            return q.copy()

        return np.concatenate([
            q,
            [gripper_rotation]
        ])

    # Calculate position and orientation errors
    def residual(q):

        q_full = full_configuration(q)

        actual_position = arm_target_position(
            q_full,
            gripper_width
        )

        position_error = actual_position - target

        R = end_effector_orientation(q_full)

        rotation_error = orientation_residual(
            R,
            approach_direction,
            closing_direction
        )

        return np.concatenate([
            position_error,
            rotation_error
        ])

    # Calculate position-only Jacobian
    def jacobian(q):

        q_full = full_configuration(q)

        J = position_jacobian(
            q_full,
            gripper_width=gripper_width
        )

        if free_roll:
            return J

        return J[:, :4]

    initial_guesses = generate_arm_guesses(
        q_initial
    )

    # Additional wrist roll guesses
    if free_roll:

        for roll in [-90, 90, 150, -150]:

            guess = q_initial.copy()

            guess[4] = np.deg2rad(roll)

            initial_guesses.append(guess)

    best_q = full_configuration(
        active_initial
    )

    best_error = np.inf
    best_score = np.inf

    for guess in initial_guesses:

        if not free_roll:
            guess = guess[:4]

        guess = np.clip(
            guess,
            lower,
            upper
        )

        # Use numerical derivatives for orientation IK
        if has_orientation:
            jacobian_method = "2-point"

        else:
            jacobian_method = jacobian

        result = least_squares(
            residual,
            guess,
            jac=jacobian_method,
            bounds=(lower, upper),
            max_nfev=1000,
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10
        )

        q_solution = full_configuration(
            result.x
        )

        actual_position = arm_target_position(
            q_solution,
            gripper_width
        )

        error = np.linalg.norm(
            actual_position - target
        )

        R = end_effector_orientation(
            q_solution
        )

        orientation_ok = orientation_satisfied(
            R,
            approach_direction,
            closing_direction
        )

        score = np.linalg.norm(
            residual(result.x)
        )

        # Save the best available solution
        if score < best_score:

            best_score = score
            best_error = error
            best_q = q_solution.copy()

        # Require both position and orientation accuracy
        if error <= TOLERANCE and orientation_ok:

            return q_solution, True, error

    return best_q, False, best_error


# Omnidirectional base inverse kinematics
def base_inverse_kinematics(base_velocity):

    base_velocity = np.asarray(
        base_velocity,
        dtype=float
    )

    if base_velocity.shape != (3,):
        raise ValueError("Expected [vx, vy, omega].")

    if not np.all(np.isfinite(base_velocity)):
        raise ValueError("Invalid base velocity.")

    J = wheel_kinematic_matrix()

    return J @ base_velocity


# World-frame velocity to wheel velocities
def base_world_inverse_kinematics(
        q_base,
        world_velocity):

    q_base = np.asarray(
        q_base,
        dtype=float
    )

    world_velocity = np.asarray(
        world_velocity,
        dtype=float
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

    # Convert world velocity to local base velocity
    R_inverse = np.array([
        [c,  s, 0],
        [-s, c, 0],
        [0,  0, 1]
    ])

    local_velocity = R_inverse @ world_velocity

    return base_inverse_kinematics(
        local_velocity
    )


# Validate mobile base workspace
def validate_base_bounds(base_bounds):

    if base_bounds is None:
        raise ValueError("Provide base workspace limits.")

    base_lower = np.asarray(
        base_bounds[0],
        dtype=float
    )

    base_upper = np.asarray(
        base_bounds[1],
        dtype=float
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

    return base_lower, base_upper


# Complete mobile manipulator inverse kinematics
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

    approach_direction, closing_direction = (
        validate_orientation(
            approach_direction,
            closing_direction
        )
    )

    if q_initial is None:
        q_initial = MOBILE_HOME.copy()

    q_initial = np.asarray(
        q_initial,
        dtype=float
    ).copy()

    if q_initial.shape != (MOBILE_DOF,):
        raise ValueError(
            "Eight configuration variables are required."
        )

    if not np.all(np.isfinite(q_initial)):
        raise ValueError("Invalid initial configuration.")

    base_lower, base_upper = validate_base_bounds(
        base_bounds
    )

    # Allow wrist roll optimization when needed
    free_roll = (
        gripper_rotation is None
        and closing_direction is not None
    )

    if not free_roll:

        if gripper_rotation is None:
            gripper_rotation = q_initial[7]

        gripper_rotation = validate_gripper_rotation(
            gripper_rotation
        )

    full_lower = np.concatenate([
        base_lower,
        LOWER_LIMITS
    ])

    full_upper = np.concatenate([
        base_upper,
        UPPER_LIMITS
    ])

    q_initial = np.clip(
        q_initial,
        full_lower,
        full_upper
    )

    if free_roll:

        lower_limits = full_lower.copy()
        upper_limits = full_upper.copy()

        active_initial = q_initial.copy()

    else:

        lower_limits = full_lower[:7]
        upper_limits = full_upper[:7]

        active_initial = q_initial[:7].copy()

    # Reconstruct complete configuration
    def full_configuration(q):

        if free_roll:
            return q.copy()

        return np.concatenate([
            q,
            [gripper_rotation]
        ])

    # Calculate position and orientation errors
    def residual(q):

        q_full = full_configuration(q)

        q_base = q_full[:3]
        q_arm = q_full[3:]

        actual_position = mobile_target_position(
            q_base,
            q_arm,
            gripper_width
        )

        position_error = actual_position - target

        T, _ = mobile_forward_kinematics(
            q_base,
            q_arm
        )

        rotation_error = orientation_residual(
            T[:3, :3],
            approach_direction,
            closing_direction
        )

        return np.concatenate([
            position_error,
            rotation_error
        ])

    # Penalize unnecessary configuration changes
    def regularized_residual(q):

        pose_error = residual(q)

        configuration_error = (
            0.001 * (q - active_initial)
        )

        return np.concatenate([
            pose_error,
            configuration_error
        ])

    # Evaluate position and orientation accuracy
    def evaluate_solution(q):

        q_full = full_configuration(q)

        q_base = q_full[:3]
        q_arm = q_full[3:]

        actual_position = mobile_target_position(
            q_base,
            q_arm,
            gripper_width
        )

        error = np.linalg.norm(
            actual_position - target
        )

        T, _ = mobile_forward_kinematics(
            q_base,
            q_arm
        )

        orientation_ok = orientation_satisfied(
            T[:3, :3],
            approach_direction,
            closing_direction
        )

        return error, orientation_ok

    arm_guesses = generate_arm_guesses(
        q_initial[3:]
    )

    if free_roll:

        for roll in [-90, 90, 150, -150]:

            guess = q_initial[3:].copy()

            guess[4] = np.deg2rad(roll)

            arm_guesses.append(guess)

    best_q = full_configuration(
        active_initial
    )

    best_error = np.inf
    best_score = np.inf
    best_cost = np.inf

    found_solution = False

    for arm_guess in arm_guesses:

        guess = np.concatenate([
            q_initial[:3],
            arm_guess
        ])

        if not free_roll:
            guess = guess[:7]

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

        error, orientation_ok = evaluate_solution(
            q_solution
        )

        # Refine the solution when necessary
        if error > TOLERANCE or not orientation_ok:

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

            error, orientation_ok = (
                evaluate_solution(q_solution)
            )

        # Configuration change cost
        cost = np.linalg.norm(
            q_solution - active_initial
        )

        score = np.linalg.norm(
            residual(q_solution)
        )

        # Select the closest successful configuration
        if error <= TOLERANCE and orientation_ok:

            if not found_solution or cost < best_cost:

                best_q = full_configuration(
                    q_solution
                )

                best_error = error
                best_cost = cost

                found_solution = True

        # Save the best unsuccessful solution
        elif not found_solution and score < best_score:

            best_q = full_configuration(
                q_solution
            )

            best_error = error
            best_score = score

    return best_q, found_solution, best_error


# Test inverse kinematics
if __name__ == "__main__":

    np.set_printoptions(
        precision=6,
        suppress=True
    )

    q_test = np.deg2rad([
        30,
        20,
        -30,
        15,
        0
    ])

    base_bounds = (
        BASE_LOWER_LIMITS,
        BASE_UPPER_LIMITS
    )

    # Test 1: Arm inverse kinematics
    print("\nTEST 1: ARM INVERSE KINEMATICS")

    target = end_effector_position(q_test)

    q_solution, success, error = (
        inverse_kinematics(target)
    )

    print("\nTarget position (m):")
    print(target)

    print("\nCalculated joint angles (degrees):")
    print(np.rad2deg(q_solution))

    print("\nCalculated position (m):")
    print(end_effector_position(q_solution))

    print("\nPosition error (m):")
    print(error)

    assert success
    assert error <= TOLERANCE

    assert np.all(
        q_solution >= LOWER_LIMITS - 1e-9
    )

    assert np.all(
        q_solution <= UPPER_LIMITS + 1e-9
    )

    print("\nTEST 1 PASSED")

    # Test 2: Desired wrist rotation
    print("\nTEST 2: GRIPPER ROTATION")

    q_solution, success, error = (
        inverse_kinematics(
            target,
            gripper_rotation=np.deg2rad(90)
        )
    )

    print("\nCalculated joint angles (degrees):")
    print(np.rad2deg(q_solution))

    print("\nPosition error (m):")
    print(error)

    assert success

    assert np.isclose(
        q_solution[4],
        np.pi / 2
    )

    print("\nTEST 2 PASSED")

    # Test 3: Unreachable arm target
    print("\nTEST 3: UNREACHABLE TARGET")

    unreachable_target = np.array([
        2.0,
        2.0,
        2.0
    ])

    q_solution, success, error = (
        inverse_kinematics(
            unreachable_target
        )
    )

    print("\nSuccess:")
    print(success)

    print("\nPosition error (m):")
    print(error)

    assert not success

    print("\nTEST 3 PASSED")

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

    print("\nTEST 4 PASSED")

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

    print("\nWheel velocities (rad/s):")
    print(wheel_velocities)

    print("\nRecovered world velocity:")
    print(recovered_world_velocity)

    assert np.allclose(
        desired_world_velocity,
        recovered_world_velocity
    )

    print("\nTEST 5 PASSED")

    # Test 6: Complete mobile inverse kinematics
    print("\nTEST 6: MOBILE INVERSE KINEMATICS")

    target = mobile_end_effector_position(
        q_base_test,
        q_test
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

    print("\nTarget world position (m):")
    print(target)

    print("\nCalculated base position (m):")
    print(q_base[:2])

    print("\nBase heading (degrees):")
    print(np.rad2deg(q_base[2]))

    print("\nArm joint angles (degrees):")
    print(np.rad2deg(q_arm))

    print("\nCalculated world position (m):")
    print(mobile_end_effector_position(
        q_base,
        q_arm
    ))

    print("\nPosition error (m):")
    print(error)

    assert success
    assert error <= TOLERANCE

    print("\nTEST 6 PASSED")

    # Test 7: Physical wrist limits
    print("\nTEST 7: PHYSICAL WRIST LIMITS")

    rejected = False

    try:

        inverse_kinematics(
            end_effector_position(HOME),
            gripper_rotation=2 * np.pi
        )

    except ValueError:

        rejected = True

        print("Invalid wrist rotation rejected.")

    assert rejected

    print("\nTEST 7 PASSED")

    # Test 8: Single moving finger grasp center
    print("\nTEST 8: GRASP CENTER INVERSE KINEMATICS")

    object_width = 0.040

    target = grasp_center_position(
        q_test,
        object_width
    )

    q_solution, success, error = (
        inverse_kinematics(
            target,
            gripper_width=object_width
        )
    )

    actual_position = grasp_center_position(
        q_solution,
        object_width
    )

    print("\nTarget grasp center (m):")
    print(target)

    print("\nCalculated grasp center (m):")
    print(actual_position)

    print("\nPosition error (m):")
    print(error)

    assert success
    assert error <= TOLERANCE

    print("\nTEST 8 PASSED")

    # Test 9: Horizontal approach orientation
    print("\nTEST 9: HORIZONTAL APPROACH")

    q_side = np.deg2rad([
        30,
        20,
        -30,
        10,
        0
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

    q_solution, success, error = (
        inverse_kinematics(
            target,
            gripper_width=0.023,
            approach_direction=approach,
            closing_direction=closing
        )
    )

    R_actual = end_effector_orientation(
        q_solution
    )

    approach_error = direction_error(
        R_actual[:, 0],
        approach
    )

    closing_error = direction_error(
        R_actual[:, 1],
        closing
    )

    print("\nPosition error (m):")
    print(error)

    print("\nApproach direction error (degrees):")
    print(np.rad2deg(approach_error))

    print("\nClosing direction error (degrees):")
    print(np.rad2deg(closing_error))

    assert success
    assert error <= TOLERANCE

    assert approach_error <= ORIENTATION_TOLERANCE
    assert closing_error <= ORIENTATION_TOLERANCE

    print("\nTEST 9 PASSED")

    # Test 10: Downward approach orientation
    print("\nTEST 10: DOWNWARD APPROACH")

    q_down = np.deg2rad([
        0,
        30,
        30,
        30,
        0
    ])

    target = grasp_center_position(
        q_down,
        0.030
    )

    approach = np.array([
        0.0,
        0.0,
        -1.0
    ])

    closing = np.array([
        0.0,
        1.0,
        0.0
    ])

    q_solution, success, error = (
        inverse_kinematics(
            target,
            gripper_width=0.030,
            approach_direction=approach,
            closing_direction=closing
        )
    )

    R_actual = end_effector_orientation(
        q_solution
    )

    approach_error = direction_error(
        R_actual[:, 0],
        approach
    )

    print("\nTarget grasp position (m):")
    print(target)

    print("\nCalculated joint angles (degrees):")
    print(np.rad2deg(q_solution))

    print("\nPosition error (m):")
    print(error)

    print("\nApproach direction error (degrees):")
    print(np.rad2deg(approach_error))

    assert success
    assert error <= TOLERANCE

    assert orientation_satisfied(
        R_actual,
        approach,
        closing
    )

    print("\nTEST 10 PASSED")

    # Test 11: Mobile grasp center
    print("\nTEST 11: MOBILE GRASP CENTER")

    object_width = 0.043

    target = mobile_grasp_center_position(
        q_base_test,
        q_test,
        object_width
    )

    q_solution, success, error = (
        mobile_inverse_kinematics(
            target,
            base_bounds=base_bounds,
            gripper_width=object_width
        )
    )

    actual_position = mobile_grasp_center_position(
        q_solution[:3],
        q_solution[3:],
        object_width
    )

    print("\nTarget grasp center (m):")
    print(target)

    print("\nCalculated grasp center (m):")
    print(actual_position)

    print("\nPosition error (m):")
    print(error)

    assert success
    assert error <= TOLERANCE

    print("\nTEST 11 PASSED")

    # Test 12: Mobile position and orientation
    print("\nTEST 12: MOBILE GRASP ORIENTATION")

    target = mobile_grasp_center_position(
        q_base_test,
        q_side,
        0.040
    )

    T_desired, _ = mobile_forward_kinematics(
        q_base_test,
        q_side
    )

    approach = T_desired[:3, 0]
    closing = T_desired[:3, 1]

    q_solution, success, error = (
        mobile_inverse_kinematics(
            target,
            base_bounds=base_bounds,
            gripper_width=0.040,
            approach_direction=approach,
            closing_direction=closing
        )
    )

    T_actual, _ = mobile_forward_kinematics(
        q_solution[:3],
        q_solution[3:]
    )

    R_actual = T_actual[:3, :3]

    print("\nPosition error (m):")
    print(error)

    print("\nApproach direction error (degrees):")
    print(np.rad2deg(
        direction_error(
            R_actual[:, 0],
            approach
        )
    ))

    print("\nClosing direction error (degrees):")
    print(np.rad2deg(
        direction_error(
            R_actual[:, 1],
            closing
        )
    ))

    assert success
    assert error <= TOLERANCE

    assert orientation_satisfied(
        R_actual,
        approach,
        closing
    )

    print("\nTEST 12 PASSED")

    print("\nALL 12 INVERSE KINEMATICS TESTS PASSED")