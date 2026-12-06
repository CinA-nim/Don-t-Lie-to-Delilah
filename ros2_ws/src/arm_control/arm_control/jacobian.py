import numpy as np

from .robot_parameters import *

from .forward_kinematics import (
    forward_kinematics,
    mobile_forward_kinematics,
    base_world_velocity,
    grasp_center_transformation,
    mobile_grasp_center_transformation,
    gripper_center_offset,
    sim_forward_kinematics,
    sim_end_effector_position,
    sim_end_effector_orientation,
    sim_mobile_forward_kinematics,
    sim_mobile_end_effector_position,
    sim_mobile_end_effector_orientation
)


def validate_vector(vector, size, name):
    vector = np.asarray(vector, dtype=float)

    if vector.shape != (size,):
        raise ValueError(
            f"{name} must contain {size} values."
        )

    if not np.all(np.isfinite(vector)):
        raise ValueError(f"Invalid {name}.")

    return vector.copy()


def validate_epsilon(epsilon):
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Epsilon must be positive.")


def validate_width(width):
    if width is None:
        return None

    width = float(width)
    gripper_center_offset(width)

    return float(np.clip(
        width,
        GRIPPER_CLOSED_WIDTH,
        GRIPPER_OPEN_WIDTH
    ))


def validate_width_velocity(width, width_dot):
    width_dot = float(width_dot)

    if not np.isfinite(width_dot):
        raise ValueError("Invalid gripper width velocity.")

    if width is None and width_dot != 0:
        raise ValueError(
            "Gripper width is required when width changes."
        )

    if width is not None:

        if (
            width <= GRIPPER_CLOSED_WIDTH + 1e-9
            and width_dot < 0
        ):
            raise ValueError(
                "Gripper cannot close beyond its limit."
            )

        if (
            width >= GRIPPER_OPEN_WIDTH - 1e-9
            and width_dot > 0
        ):
            raise ValueError(
                "Gripper cannot open beyond its limit."
            )

    return width_dot


def arm_transformation(q, gripper_width=None):
    if gripper_width is None:
        T, _ = forward_kinematics(q)
        return T

    return grasp_center_transformation(
        q, gripper_width
    )


def mobile_transformation(
        q_base,
        q_arm,
        gripper_width=None):

    if gripper_width is None:
        T, _ = mobile_forward_kinematics(
            q_base, q_arm
        )
        return T

    return mobile_grasp_center_transformation(
        q_base,
        q_arm,
        gripper_width
    )


def end_effector_position(q, gripper_width=None):
    T = arm_transformation(q, gripper_width)

    return T[:3, 3]


def end_effector_orientation(q):
    T, _ = forward_kinematics(q)

    return T[:3, :3]


def mobile_end_effector_position(
        q_base,
        q_arm,
        gripper_width=None):

    T = mobile_transformation(
        q_base,
        q_arm,
        gripper_width
    )

    return T[:3, 3]


def mobile_end_effector_orientation(q_base, q_arm):
    T, _ = mobile_forward_kinematics(
        q_base, q_arm
    )

    return T[:3, :3]


def skew_to_vector(S):
    return np.array([
        S[2, 1],
        S[0, 2],
        S[1, 0]
    ])


# Numerical differentiation

def numerical_position_jacobian(
        q,
        position_function,
        epsilon=1e-6):

    validate_epsilon(epsilon)

    q = np.asarray(q, dtype=float)

    if q.ndim != 1 or not np.all(np.isfinite(q)):
        raise ValueError("Invalid configuration.")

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


def numerical_geometric_jacobian(
        q,
        transformation_function,
        epsilon=1e-6):

    validate_epsilon(epsilon)

    q = np.asarray(q, dtype=float)

    if q.ndim != 1 or not np.all(np.isfinite(q)):
        raise ValueError("Invalid configuration.")

    J = np.zeros((6, len(q)))

    T = transformation_function(q)
    R = T[:3, :3]

    for i in range(len(q)):
        q_plus = q.copy()
        q_minus = q.copy()

        q_plus[i] += epsilon
        q_minus[i] -= epsilon

        T_plus = transformation_function(q_plus)
        T_minus = transformation_function(q_minus)

        J[:3, i] = (
            T_plus[:3, 3] - T_minus[:3, 3]
        ) / (2 * epsilon)

        R_dot = (
            T_plus[:3, :3] - T_minus[:3, :3]
        ) / (2 * epsilon)

        S = R_dot @ R.T
        S = 0.5 * (S - S.T)

        J[3:, i] = skew_to_vector(S)

    return J


# Physical robot Jacobians

def calculate_jacobian(
        q,
        epsilon=1e-6,
        gripper_width=None):

    q = validate_vector(
        q, DOF, "arm configuration"
    )

    gripper_width = validate_width(gripper_width)

    return numerical_position_jacobian(
        q,
        lambda angles: end_effector_position(
            angles, gripper_width
        ),
        epsilon
    )


def calculate_geometric_jacobian(
        q,
        epsilon=1e-6,
        gripper_width=None):

    q = validate_vector(
        q, DOF, "arm configuration"
    )

    gripper_width = validate_width(gripper_width)

    return numerical_geometric_jacobian(
        q,
        lambda angles: arm_transformation(
            angles, gripper_width
        ),
        epsilon
    )


def calculate_mobile_jacobian(
        q_base,
        q_arm,
        epsilon=1e-6,
        gripper_width=None):

    q_base = validate_vector(
        q_base, 3, "base configuration"
    )

    q_arm = validate_vector(
        q_arm, DOF, "arm configuration"
    )

    gripper_width = validate_width(gripper_width)

    q = np.concatenate([q_base, q_arm])

    return numerical_position_jacobian(
        q,
        lambda config: mobile_end_effector_position(
            config[:3],
            config[3:],
            gripper_width
        ),
        epsilon
    )


def calculate_mobile_geometric_jacobian(
        q_base,
        q_arm,
        epsilon=1e-6,
        gripper_width=None):

    q_base = validate_vector(
        q_base, 3, "base configuration"
    )

    q_arm = validate_vector(
        q_arm, DOF, "arm configuration"
    )

    gripper_width = validate_width(gripper_width)

    q = np.concatenate([q_base, q_arm])

    return numerical_geometric_jacobian(
        q,
        lambda config: mobile_transformation(
            config[:3],
            config[3:],
            gripper_width
        ),
        epsilon
    )


def gripper_width_jacobian(q):
    q = validate_vector(
        q, DOF, "arm configuration"
    )

    R = end_effector_orientation(q)

    return 0.5 * R[:, 1]


def mobile_gripper_width_jacobian(q_base, q_arm):
    q_base = validate_vector(
        q_base, 3, "base configuration"
    )

    q_arm = validate_vector(
        q_arm, DOF, "arm configuration"
    )

    R = mobile_end_effector_orientation(
        q_base, q_arm
    )

    return 0.5 * R[:, 1]


def calculate_grasp_jacobian(
        q,
        gripper_width,
        epsilon=1e-6):

    gripper_width = validate_width(gripper_width)

    if gripper_width is None:
        raise ValueError("Gripper width is required.")

    J_arm = calculate_jacobian(
        q,
        epsilon=epsilon,
        gripper_width=gripper_width
    )

    J_width = gripper_width_jacobian(q)

    return np.column_stack([J_arm, J_width])


def calculate_grasp_geometric_jacobian(
        q,
        gripper_width,
        epsilon=1e-6):

    gripper_width = validate_width(gripper_width)

    if gripper_width is None:
        raise ValueError("Gripper width is required.")

    J_arm = calculate_geometric_jacobian(
        q,
        epsilon=epsilon,
        gripper_width=gripper_width
    )

    J_width = np.concatenate([
        gripper_width_jacobian(q),
        np.zeros(3)
    ])

    return np.column_stack([J_arm, J_width])


def calculate_mobile_grasp_jacobian(
        q_base,
        q_arm,
        gripper_width,
        epsilon=1e-6):

    gripper_width = validate_width(gripper_width)

    if gripper_width is None:
        raise ValueError("Gripper width is required.")

    J_mobile = calculate_mobile_jacobian(
        q_base,
        q_arm,
        epsilon=epsilon,
        gripper_width=gripper_width
    )

    J_width = mobile_gripper_width_jacobian(
        q_base, q_arm
    )

    return np.column_stack([J_mobile, J_width])


def calculate_mobile_grasp_geometric_jacobian(
        q_base,
        q_arm,
        gripper_width,
        epsilon=1e-6):

    gripper_width = validate_width(gripper_width)

    if gripper_width is None:
        raise ValueError("Gripper width is required.")

    J_mobile = calculate_mobile_geometric_jacobian(
        q_base,
        q_arm,
        epsilon=epsilon,
        gripper_width=gripper_width
    )

    J_width = np.concatenate([
        mobile_gripper_width_jacobian(
            q_base, q_arm
        ),
        np.zeros(3)
    ])

    return np.column_stack([J_mobile, J_width])


# Physical robot velocity kinematics

def end_effector_velocity(
        q,
        q_dot,
        gripper_width=None,
        width_dot=0.0):

    q_dot = validate_vector(
        q_dot, DOF, "arm velocity"
    )

    gripper_width = validate_width(gripper_width)

    width_dot = validate_width_velocity(
        gripper_width, width_dot
    )

    J = calculate_jacobian(
        q, gripper_width=gripper_width
    )

    velocity = J @ q_dot

    if gripper_width is not None:
        velocity += (
            gripper_width_jacobian(q) * width_dot
        )

    return velocity


def end_effector_twist(
        q,
        q_dot,
        gripper_width=None,
        width_dot=0.0):

    q_dot = validate_vector(
        q_dot, DOF, "arm velocity"
    )

    gripper_width = validate_width(gripper_width)

    width_dot = validate_width_velocity(
        gripper_width, width_dot
    )

    J = calculate_geometric_jacobian(
        q, gripper_width=gripper_width
    )

    twist = J @ q_dot

    if gripper_width is not None:
        twist[:3] += (
            gripper_width_jacobian(q) * width_dot
        )

    return twist


def mobile_end_effector_velocity(
        q_base,
        q_arm,
        q_base_dot,
        q_arm_dot,
        gripper_width=None,
        width_dot=0.0):

    q_base_dot = validate_vector(
        q_base_dot, 3, "base velocity"
    )

    q_arm_dot = validate_vector(
        q_arm_dot, DOF, "arm velocity"
    )

    gripper_width = validate_width(gripper_width)

    width_dot = validate_width_velocity(
        gripper_width, width_dot
    )

    q_dot = np.concatenate([
        q_base_dot, q_arm_dot
    ])

    J = calculate_mobile_jacobian(
        q_base,
        q_arm,
        gripper_width=gripper_width
    )

    velocity = J @ q_dot

    if gripper_width is not None:
        velocity += (
            mobile_gripper_width_jacobian(
                q_base, q_arm
            ) * width_dot
        )

    return velocity


def mobile_end_effector_twist(
        q_base,
        q_arm,
        q_base_dot,
        q_arm_dot,
        gripper_width=None,
        width_dot=0.0):

    q_base_dot = validate_vector(
        q_base_dot, 3, "base velocity"
    )

    q_arm_dot = validate_vector(
        q_arm_dot, DOF, "arm velocity"
    )

    gripper_width = validate_width(gripper_width)

    width_dot = validate_width_velocity(
        gripper_width, width_dot
    )

    q_dot = np.concatenate([
        q_base_dot, q_arm_dot
    ])

    J = calculate_mobile_geometric_jacobian(
        q_base,
        q_arm,
        gripper_width=gripper_width
    )

    twist = J @ q_dot

    if gripper_width is not None:
        twist[:3] += (
            mobile_gripper_width_jacobian(
                q_base, q_arm
            ) * width_dot
        )

    return twist


def wheel_to_end_effector_twist(
        q_base,
        q_arm,
        wheel_velocities,
        q_arm_dot,
        gripper_width=None,
        width_dot=0.0):

    q_base_dot = base_world_velocity(
        q_base, wheel_velocities
    )

    return mobile_end_effector_twist(
        q_base,
        q_arm,
        q_base_dot,
        q_arm_dot,
        gripper_width=gripper_width,
        width_dot=width_dot
    )


# MuJoCo Jacobians

def sim_arm_transformation(q):
    T, _ = sim_forward_kinematics(q)

    return T


def sim_mobile_transformation(q_base, q_arm):
    T, _ = sim_mobile_forward_kinematics(
        q_base, q_arm
    )

    return T


def calculate_sim_jacobian(q, epsilon=1e-6):
    q = validate_vector(
        q, SIM_DOF, "simulation arm configuration"
    )

    return numerical_position_jacobian(
        q,
        sim_end_effector_position,
        epsilon
    )


def calculate_sim_geometric_jacobian(
        q, epsilon=1e-6):

    q = validate_vector(
        q, SIM_DOF, "simulation arm configuration"
    )

    return numerical_geometric_jacobian(
        q,
        sim_arm_transformation,
        epsilon
    )


def calculate_sim_mobile_jacobian(
        q_base,
        q_arm,
        epsilon=1e-6):

    q_base = validate_vector(
        q_base, 3, "simulation base configuration"
    )

    q_arm = validate_vector(
        q_arm, SIM_DOF, "simulation arm configuration"
    )

    q = np.concatenate([q_base, q_arm])

    return numerical_position_jacobian(
        q,
        lambda config: sim_mobile_end_effector_position(
            config[:3], config[3:]
        ),
        epsilon
    )


def calculate_sim_mobile_geometric_jacobian(
        q_base,
        q_arm,
        epsilon=1e-6):

    q_base = validate_vector(
        q_base, 3, "simulation base configuration"
    )

    q_arm = validate_vector(
        q_arm, SIM_DOF, "simulation arm configuration"
    )

    q = np.concatenate([q_base, q_arm])

    return numerical_geometric_jacobian(
        q,
        lambda config: sim_mobile_transformation(
            config[:3], config[3:]
        ),
        epsilon
    )


# MuJoCo velocity kinematics

def sim_end_effector_velocity(q, q_dot):
    q_dot = validate_vector(
        q_dot, SIM_DOF, "simulation arm velocity"
    )

    J = calculate_sim_jacobian(q)

    return J @ q_dot


def sim_end_effector_twist(q, q_dot):
    q_dot = validate_vector(
        q_dot, SIM_DOF, "simulation arm velocity"
    )

    J = calculate_sim_geometric_jacobian(q)

    return J @ q_dot


def sim_mobile_end_effector_velocity(
        q_base,
        q_arm,
        q_base_dot,
        q_arm_dot):

    q_base_dot = validate_vector(
        q_base_dot, 3, "world base velocity"
    )

    q_arm_dot = validate_vector(
        q_arm_dot, SIM_DOF, "simulation arm velocity"
    )

    q_dot = np.concatenate([
        q_base_dot, q_arm_dot
    ])

    J = calculate_sim_mobile_jacobian(
        q_base, q_arm
    )

    return J @ q_dot


def sim_mobile_end_effector_twist(
        q_base,
        q_arm,
        q_base_dot,
        q_arm_dot):

    q_base_dot = validate_vector(
        q_base_dot, 3, "world base velocity"
    )

    q_arm_dot = validate_vector(
        q_arm_dot, SIM_DOF, "simulation arm velocity"
    )

    q_dot = np.concatenate([
        q_base_dot, q_arm_dot
    ])

    J = calculate_sim_mobile_geometric_jacobian(
        q_base, q_arm
    )

    return J @ q_dot


def sim_base_body_to_world_velocity(
        q_base,
        body_velocity):

    q_base = validate_vector(
        q_base, 3, "simulation base configuration"
    )

    body_velocity = validate_vector(
        body_velocity, 3, "body velocity"
    )

    psi = q_base[2]

    c = np.cos(psi)
    s = np.sin(psi)

    R = np.array([
        [c, -s, 0.0],
        [s,  c, 0.0],
        [0.0, 0.0, 1.0]
    ])

    return R @ body_velocity


def sim_body_to_end_effector_twist(
        q_base,
        q_arm,
        body_velocity,
        q_arm_dot):

    q_base_dot = sim_base_body_to_world_velocity(
        q_base, body_velocity
    )

    return sim_mobile_end_effector_twist(
        q_base,
        q_arm,
        q_base_dot,
        q_arm_dot
    )


# Singularity and damped inverse

def check_singularity(
        J,
        expected_rank=None,
        tolerance=1e-6):

    J = np.asarray(J, dtype=float)

    if J.ndim != 2 or min(J.shape) == 0:
        raise ValueError("Expected a Jacobian matrix.")

    if not np.all(np.isfinite(J)):
        raise ValueError("Invalid Jacobian matrix.")

    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Invalid rank tolerance.")

    if expected_rank is None:
        expected_rank = min(J.shape)

    if expected_rank < 0 or expected_rank > min(J.shape):
        raise ValueError("Invalid expected rank.")

    singular_values = np.linalg.svd(
        J, compute_uv=False
    )

    rank = np.linalg.matrix_rank(
        J, tol=tolerance
    )

    singular = rank < expected_rank

    return rank, singular, singular_values


def damped_pseudoinverse(J, damping=0.01):
    J = np.asarray(J, dtype=float)

    if J.ndim != 2 or min(J.shape) == 0:
        raise ValueError("Invalid Jacobian dimensions.")

    if not np.all(np.isfinite(J)):
        raise ValueError("Invalid Jacobian values.")

    if not np.isfinite(damping) or damping <= 0:
        raise ValueError("Damping must be positive.")

    U, singular_values, Vt = np.linalg.svd(
        J, full_matrices=False
    )

    gains = singular_values / (
        singular_values**2 + damping**2
    )

    return Vt.T @ np.diag(gains) @ U.T


def limit_vector_magnitude(vector, maximum):
    vector = np.asarray(vector, dtype=float)

    if not np.all(np.isfinite(vector)):
        raise ValueError("Invalid vector.")

    if not np.isfinite(maximum) or maximum <= 0:
        raise ValueError("Maximum must be positive.")

    magnitude = np.linalg.norm(vector)

    if magnitude > maximum:
        vector = vector * maximum / magnitude

    return vector


def sim_cartesian_inverse_velocity(
        q,
        desired_velocity,
        damping=0.01,
        max_joint_velocity=0.5,
        lock_wrist_roll=True):

    q = validate_vector(
        q, SIM_DOF, "simulation arm configuration"
    )

    desired_velocity = validate_vector(
        desired_velocity, 3, "Cartesian velocity"
    )

    J = calculate_sim_jacobian(q)

    if lock_wrist_roll:
        J_active = J[:, :4]
    else:
        J_active = J

    q_dot_active = (
        damped_pseudoinverse(J_active, damping)
        @ desired_velocity
    )

    q_dot = np.zeros(SIM_DOF)

    if lock_wrist_roll:
        q_dot[:4] = q_dot_active
    else:
        q_dot[:] = q_dot_active

    q_dot = limit_vector_magnitude(
        q_dot, max_joint_velocity
    )

    for i in range(SIM_DOF):

        if (
            q[i] <= SIM_LOWER_LIMITS[i] + 1e-9
            and q_dot[i] < 0
        ):
            q_dot[i] = 0.0

        if (
            q[i] >= SIM_UPPER_LIMITS[i] - 1e-9
            and q_dot[i] > 0
        ):
            q_dot[i] = 0.0

    return q_dot


# Cartesian feedback correction

def sim_cartesian_position_error(target, q_actual):
    target = validate_vector(
        target, 3, "target position"
    )

    q_actual = validate_vector(
        q_actual, SIM_DOF, "measured arm configuration"
    )

    actual_position = sim_end_effector_position(
        q_actual
    )

    return target - actual_position


def sim_cartesian_correction_velocity(
        target,
        q_actual,
        gain=2.0,
        damping=0.01,
        max_cartesian_velocity=0.03,
        max_joint_velocity=0.5,
        tolerance=0.001,
        lock_wrist_roll=True):

    if not np.isfinite(gain) or gain <= 0:
        raise ValueError("Gain must be positive.")

    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Tolerance must be positive.")

    error = sim_cartesian_position_error(
        target, q_actual
    )

    error_norm = np.linalg.norm(error)

    if error_norm <= tolerance:
        return np.zeros(SIM_DOF), error_norm, True

    desired_velocity = limit_vector_magnitude(
        gain * error,
        max_cartesian_velocity
    )

    q_dot = sim_cartesian_inverse_velocity(
        q_actual,
        desired_velocity,
        damping=damping,
        max_joint_velocity=max_joint_velocity,
        lock_wrist_roll=lock_wrist_roll
    )

    return q_dot, error_norm, False


def sim_cartesian_position_correction(
        target,
        q_actual,
        q_command=None,
        damping=0.01,
        gain=0.5,
        max_joint_step=np.deg2rad(2.0),
        tolerance=0.001,
        lock_wrist_roll=True):

    q_actual = validate_vector(
        q_actual, SIM_DOF, "measured arm configuration"
    )

    if q_command is None:
        q_command = q_actual.copy()

    q_command = validate_vector(
        q_command, SIM_DOF, "commanded arm configuration"
    )

    if not np.isfinite(gain) or gain <= 0:
        raise ValueError("Gain must be positive.")

    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Tolerance must be positive.")

    if not np.isfinite(max_joint_step) or max_joint_step <= 0:
        raise ValueError("Maximum joint step must be positive.")

    if np.any(q_command < SIM_LOWER_LIMITS - 1e-9):
        raise ValueError("Command below joint limits.")

    if np.any(q_command > SIM_UPPER_LIMITS + 1e-9):
        raise ValueError("Command above joint limits.")

    error = sim_cartesian_position_error(
        target, q_actual
    )

    error_norm = np.linalg.norm(error)

    if error_norm <= tolerance:
        return q_command, error_norm, True

    J = calculate_sim_jacobian(q_actual)

    if lock_wrist_roll:
        J_active = J[:, :4]
    else:
        J_active = J

    delta_active = gain * (
        damped_pseudoinverse(J_active, damping)
        @ error
    )

    delta_q = np.zeros(SIM_DOF)

    if lock_wrist_roll:
        delta_q[:4] = delta_active
    else:
        delta_q[:] = delta_active

    delta_q = limit_vector_magnitude(
        delta_q, max_joint_step
    )

    q_corrected = np.clip(
        q_command + delta_q,
        SIM_LOWER_LIMITS,
        SIM_UPPER_LIMITS
    )

    if lock_wrist_roll:
        q_corrected[4] = q_command[4]

    return q_corrected, error_norm, False


# Test utilities

def numerical_twist(
        q,
        q_dot,
        transformation_function,
        dt=1e-6):

    T_plus = transformation_function(
        q + q_dot * dt
    )

    T_minus = transformation_function(
        q - q_dot * dt
    )

    T_current = transformation_function(q)

    velocity = (
        T_plus[:3, 3] - T_minus[:3, 3]
    ) / (2 * dt)

    R_dot = (
        T_plus[:3, :3] - T_minus[:3, :3]
    ) / (2 * dt)

    S = R_dot @ T_current[:3, :3].T
    S = 0.5 * (S - S.T)

    return np.concatenate([
        velocity,
        skew_to_vector(S)
    ])


def check_matrix(J, shape, expected_rank):
    rank, singular, values = check_singularity(
        J, expected_rank=expected_rank
    )

    print("Jacobian:")
    print(J)
    print("Dimensions:", J.shape)
    print("Rank:", rank)
    print("Singular:", singular)
    print("Singular values:", values)

    assert J.shape == shape
    assert rank == expected_rank
    assert not singular


def test_passed(number):
    print(f"TEST {number} PASSED")


# Physical robot tests

def run_physical_jacobian_tests():

    q_home = HOME.copy()

    q_test = np.deg2rad([
        30, 20, -30, 15, 0
    ])

    q_dot = np.array([
        0.1, 0.2, 0.1, 0.1, 0.5
    ])

    q_base = np.array([
        0.5, 0.3, np.deg2rad(30)
    ])

    q_base_dot = np.array([
        0.2, 0.1, 0.3
    ])

    q_mobile = np.concatenate([
        q_base, q_test
    ])

    q_mobile_dot = np.concatenate([
        q_base_dot, q_dot
    ])

    width = 0.040
    width_dot = 0.020

    print("\nPHYSICAL ROBOT JACOBIAN TESTS")

    print("\nTEST 1: HOME POSITION JACOBIAN")

    J_home = calculate_jacobian(q_home)

    expected_home = np.array([
        [0.0, 0.140, 0.140, 0.0, 0.0],
        [0.105, 0.0, 0.0, 0.0, 0.0],
        [0.0, -0.065, -0.180, -0.180, 0.0]
    ])

    check_matrix(J_home, (3, DOF), 3)

    assert np.allclose(
        J_home, expected_home, atol=1e-6
    )

    test_passed(1)

    print("\nTEST 2: ARM POSITION JACOBIAN")

    J_arm = calculate_jacobian(q_test)

    check_matrix(J_arm, (3, DOF), 3)

    assert np.allclose(
        J_arm[:, 4], np.zeros(3), atol=1e-6
    )

    test_passed(2)

    print("\nTEST 3: ARM GEOMETRIC JACOBIAN")

    J_geo = calculate_geometric_jacobian(q_test)

    check_matrix(J_geo, (6, DOF), 5)

    assert np.allclose(
        J_geo[:3], J_arm, atol=1e-6
    )

    test_passed(3)

    print("\nTEST 4: ARM END-EFFECTOR VELOCITY")

    velocity = end_effector_velocity(
        q_test, q_dot
    )

    twist = end_effector_twist(
        q_test, q_dot
    )

    print("Linear velocity:", velocity)
    print("Angular velocity:", twist[3:])

    assert np.allclose(
        velocity, twist[:3], atol=1e-6
    )

    test_passed(4)

    print("\nTEST 5: GRIPPER ROTATION")

    roll_velocity = np.array([
        0.0, 0.0, 0.0, 0.0, 1.0
    ])

    roll_twist = end_effector_twist(
        q_test, roll_velocity
    )

    R = end_effector_orientation(q_test)

    print("Roll twist:", roll_twist)

    assert np.allclose(
        roll_twist[:3], np.zeros(3), atol=1e-6
    )

    assert np.allclose(
        roll_twist[3:], R[:, 0], atol=1e-6
    )

    test_passed(5)

    print("\nTEST 6: MOBILE POSITION JACOBIAN")

    J_mobile = calculate_mobile_jacobian(
        q_base, q_test
    )

    check_matrix(
        J_mobile, (3, MOBILE_DOF), 3
    )

    expected_translation = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.0, 0.0]
    ])

    assert np.allclose(
        J_mobile[:, :2],
        expected_translation,
        atol=1e-6
    )

    test_passed(6)

    print("\nTEST 7: MOBILE GEOMETRIC JACOBIAN")

    J_mobile_geo = calculate_mobile_geometric_jacobian(
        q_base, q_test
    )

    check_matrix(
        J_mobile_geo, (6, MOBILE_DOF), 6
    )

    assert np.allclose(
        J_mobile_geo[:3], J_mobile, atol=1e-6
    )

    test_passed(7)

    print("\nTEST 8: MOBILE END-EFFECTOR VELOCITY")

    mobile_velocity = mobile_end_effector_velocity(
        q_base,
        q_test,
        q_base_dot,
        q_dot
    )

    mobile_twist = mobile_end_effector_twist(
        q_base,
        q_test,
        q_base_dot,
        q_dot
    )

    print("Mobile twist:", mobile_twist)

    assert np.allclose(
        mobile_velocity,
        mobile_twist[:3],
        atol=1e-6
    )

    test_passed(8)

    print("\nTEST 9: WHEEL-TO-GRIPPER VELOCITY")

    wheel_velocities = np.array([
        0.0, -4.075414, 4.075414
    ])

    wheel_twist = wheel_to_end_effector_twist(
        q_base,
        q_test,
        wheel_velocities,
        q_dot
    )

    base_dot = base_world_velocity(
        q_base, wheel_velocities
    )

    expected_twist = mobile_end_effector_twist(
        q_base,
        q_test,
        base_dot,
        q_dot
    )

    print("Wheel twist:", wheel_twist)

    assert np.allclose(
        wheel_twist,
        expected_twist,
        atol=1e-6
    )

    test_passed(9)

    print("\nTEST 10: VELOCITY VERIFICATION")

    expected_twist = numerical_twist(
        q_mobile,
        q_mobile_dot,
        lambda config: mobile_transformation(
            config[:3], config[3:]
        )
    )

    print("Calculated twist:", mobile_twist)
    print("Numerical twist:", expected_twist)

    assert np.allclose(
        mobile_twist,
        expected_twist,
        atol=1e-6
    )

    test_passed(10)

    print("\nTEST 11: GRASP CENTER JACOBIAN")

    J_grasp = calculate_jacobian(
        q_test, gripper_width=width
    )

    offset = (
        width - GRIPPER_CLOSED_WIDTH
    ) / 2

    expected_roll = np.cross(
        R[:, 0],
        offset * R[:, 1]
    )

    print("Grasp Jacobian:")
    print(J_grasp)

    assert np.allclose(
        J_grasp[:, 4],
        expected_roll,
        atol=1e-6
    )

    assert np.isclose(
        np.linalg.norm(J_grasp[:, 4]),
        offset,
        atol=1e-6
    )

    test_passed(11)

    print("\nTEST 12: GRIPPER WIDTH VELOCITY")

    opening_velocity = end_effector_velocity(
        HOME,
        np.zeros(DOF),
        gripper_width=width,
        width_dot=width_dot
    )

    closing_velocity = end_effector_velocity(
        HOME,
        np.zeros(DOF),
        gripper_width=width,
        width_dot=-width_dot
    )

    expected_opening = np.array([
        0.0, 0.010, 0.0
    ])

    print("Opening velocity:", opening_velocity)
    print("Closing velocity:", closing_velocity)

    assert np.allclose(
        opening_velocity,
        expected_opening,
        atol=1e-6
    )

    assert np.allclose(
        closing_velocity,
        -expected_opening,
        atol=1e-6
    )

    test_passed(12)

    print("\nTEST 13: AUGMENTED GRASP JACOBIANS")

    J_arm_grasp = calculate_grasp_jacobian(
        q_test, width
    )

    J_arm_grasp_geo = calculate_grasp_geometric_jacobian(
        q_test, width
    )

    J_mobile_grasp = calculate_mobile_grasp_jacobian(
        q_base, q_test, width
    )

    J_mobile_grasp_geo = (
        calculate_mobile_grasp_geometric_jacobian(
            q_base, q_test, width
        )
    )

    print("Arm grasp:", J_arm_grasp.shape)
    print("Arm grasp geometric:", J_arm_grasp_geo.shape)
    print("Mobile grasp:", J_mobile_grasp.shape)
    print("Mobile grasp geometric:", J_mobile_grasp_geo.shape)

    assert J_arm_grasp.shape == (3, DOF + 1)

    assert J_arm_grasp_geo.shape == (6, DOF + 1)

    assert J_mobile_grasp.shape == (3, MOBILE_DOF + 1)

    assert J_mobile_grasp_geo.shape == (6, MOBILE_DOF + 1)

    assert np.allclose(
        J_arm_grasp_geo[:3],
        J_arm_grasp,
        atol=1e-6
    )

    assert np.allclose(
        J_mobile_grasp_geo[:3],
        J_mobile_grasp,
        atol=1e-6
    )

    assert np.allclose(
        J_arm_grasp_geo[3:, -1],
        np.zeros(3),
        atol=1e-6
    )

    assert np.allclose(
        J_mobile_grasp_geo[3:, -1],
        np.zeros(3),
        atol=1e-6
    )

    test_passed(13)

    print("\nTEST 14: COMPLETE GRASP CENTER VELOCITY")

    grasp_twist = mobile_end_effector_twist(
        q_base,
        q_test,
        q_base_dot,
        q_dot,
        gripper_width=width,
        width_dot=width_dot
    )

    complete_configuration = np.concatenate([
        q_mobile, [width]
    ])

    complete_velocity = np.concatenate([
        q_mobile_dot, [width_dot]
    ])

    expected_twist = (
        J_mobile_grasp_geo @ complete_velocity
    )

    numerical_result = numerical_twist(
        complete_configuration,
        complete_velocity,
        lambda config: mobile_transformation(
            config[:3],
            config[3:8],
            config[8]
        )
    )

    print("Calculated twist:", grasp_twist)
    print("Numerical twist:", numerical_result)

    assert np.allclose(
        grasp_twist,
        expected_twist,
        atol=1e-6
    )

    assert np.allclose(
        grasp_twist,
        numerical_result,
        atol=1e-6
    )

    test_passed(14)

    print("\nALL 14 PHYSICAL JACOBIAN TESTS PASSED")


# MuJoCo tests

def run_sim_jacobian_tests():

    q_home = SIM_HOME.copy()

    q_test = np.deg2rad([
        30, 20, -30, 15, 45
    ])

    q_dot = np.array([
        0.1, 0.2, 0.1, 0.1, 0.5
    ])

    q_base = np.array([
        0.5, 0.3, np.deg2rad(30)
    ])

    q_base_dot = np.array([
        0.2, 0.1, 0.3
    ])

    q_mobile = np.concatenate([
        q_base, q_test
    ])

    q_mobile_dot = np.concatenate([
        q_base_dot, q_dot
    ])

    print("\nMUJOCO JACOBIAN TESTS")

    print("\nTEST 15: SIMULATION HOME JACOBIAN")

    J_home = calculate_sim_jacobian(q_home)

    expected = np.column_stack([
        np.cross(
            SIM_JOINT_AXES[i],
            SIM_HOME_FINGERTIP - SIM_JOINT_POINTS[i]
        )
        for i in range(SIM_DOF)
    ])

    check_matrix(
        J_home, (3, SIM_DOF), 3
    )

    print("Analytical Jacobian:")
    print(expected)

    assert np.allclose(
        J_home, expected, atol=1e-6
    )

    test_passed(15)

    print("\nTEST 16: SIMULATION POSITION JACOBIAN")

    J = calculate_sim_jacobian(q_test)

    check_matrix(J, (3, SIM_DOF), 3)

    test_passed(16)

    print("\nTEST 17: SIMULATION GEOMETRIC JACOBIAN")

    J_geo = calculate_sim_geometric_jacobian(q_test)

    check_matrix(J_geo, (6, SIM_DOF), 5)

    assert np.allclose(
        J_geo[:3], J, atol=1e-6
    )

    test_passed(17)

    print("\nTEST 18: SIMULATION WRIST ROLL")

    roll_velocity = np.array([
        0.0, 0.0, 0.0, 0.0, 1.0
    ])

    roll_twist = sim_end_effector_twist(
        q_test, roll_velocity
    )

    print("Linear velocity:", roll_twist[:3])
    print("Angular velocity:", roll_twist[3:])

    assert np.linalg.norm(roll_twist[:3]) > 1e-6

    assert np.isclose(
        np.linalg.norm(roll_twist[3:]),
        1.0,
        atol=1e-6
    )

    test_passed(18)

    print("\nTEST 19: SIMULATION ARM VELOCITY")

    velocity = sim_end_effector_velocity(
        q_test, q_dot
    )

    twist = sim_end_effector_twist(
        q_test, q_dot
    )

    expected_twist = numerical_twist(
        q_test,
        q_dot,
        sim_arm_transformation
    )

    print("Calculated twist:", twist)
    print("Numerical twist:", expected_twist)

    assert np.allclose(
        velocity,
        expected_twist[:3],
        atol=1e-6
    )

    assert np.allclose(
        twist, expected_twist, atol=1e-6
    )

    test_passed(19)

    print("\nTEST 20: SIMULATION MOBILE POSITION JACOBIAN")

    J_mobile = calculate_sim_mobile_jacobian(
        q_base, q_test
    )

    check_matrix(
        J_mobile, (3, SIM_MOBILE_DOF), 3
    )

    expected_translation = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.0, 0.0]
    ])

    assert np.allclose(
        J_mobile[:, :2],
        expected_translation,
        atol=1e-6
    )

    test_passed(20)

    print("\nTEST 21: SIMULATION MOBILE GEOMETRIC JACOBIAN")

    J_mobile_geo = calculate_sim_mobile_geometric_jacobian(
        q_base, q_test
    )

    check_matrix(
        J_mobile_geo, (6, SIM_MOBILE_DOF), 6
    )

    assert np.allclose(
        J_mobile_geo[:3],
        J_mobile,
        atol=1e-6
    )

    test_passed(21)

    print("\nTEST 22: SIMULATION MOBILE VELOCITY")

    mobile_velocity = sim_mobile_end_effector_velocity(
        q_base,
        q_test,
        q_base_dot,
        q_dot
    )

    mobile_twist = sim_mobile_end_effector_twist(
        q_base,
        q_test,
        q_base_dot,
        q_dot
    )

    expected_twist = numerical_twist(
        q_mobile,
        q_mobile_dot,
        lambda config: sim_mobile_transformation(
            config[:3], config[3:]
        )
    )

    print("Calculated twist:", mobile_twist)
    print("Numerical twist:", expected_twist)

    assert np.allclose(
        mobile_velocity,
        expected_twist[:3],
        atol=1e-6
    )

    assert np.allclose(
        mobile_twist,
        expected_twist,
        atol=1e-6
    )

    test_passed(22)

    print("\nTEST 23: BASE VELOCITY TRANSFORMATION")

    base_test = np.array([
        0.0, 0.0, np.pi / 2
    ])

    body_velocity = np.array([
        0.2, 0.0, 0.3
    ])

    world_velocity = sim_base_body_to_world_velocity(
        base_test, body_velocity
    )

    expected = np.array([
        0.0, 0.2, 0.3
    ])

    print("World velocity:", world_velocity)

    assert np.allclose(
        world_velocity, expected, atol=1e-6
    )

    body_twist = sim_body_to_end_effector_twist(
        base_test,
        q_test,
        body_velocity,
        q_dot
    )

    expected_twist = sim_mobile_end_effector_twist(
        base_test,
        q_test,
        expected,
        q_dot
    )

    assert np.allclose(
        body_twist,
        expected_twist,
        atol=1e-6
    )

    test_passed(23)

    print("\nTEST 24: DAMPED INVERSE JACOBIAN")

    desired_velocity = np.array([
        0.005, -0.003, 0.004
    ])

    calculated_q_dot = sim_cartesian_inverse_velocity(
        q_test,
        desired_velocity,
        damping=0.001,
        max_joint_velocity=1.0,
        lock_wrist_roll=True
    )

    recovered_velocity = J @ calculated_q_dot

    velocity_error = np.linalg.norm(
        desired_velocity - recovered_velocity
    )

    print("Desired velocity:", desired_velocity)
    print("Recovered velocity:", recovered_velocity)
    print("Velocity error (m/s):", velocity_error)

    assert np.isclose(
        calculated_q_dot[4], 0.0
    )

    assert velocity_error <= 1e-4

    test_passed(24)

    print("\nTEST 25: SINGULAR JACOBIAN STABILITY")

    J_singular = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0]
    ])

    J_inverse = damped_pseudoinverse(
        J_singular, damping=0.01
    )

    print("Damped inverse:")
    print(J_inverse)

    assert np.all(np.isfinite(J_inverse))

    assert np.linalg.norm(
        J_inverse, ord=2
    ) <= 50.0

    test_passed(25)

    print("\nTEST 26: CARTESIAN POSITION CORRECTION")

    target = sim_end_effector_position(q_test)

    q_actual = q_test + np.deg2rad([
        0.0, 1.5, 1.0, 0.3, 0.0
    ])

    initial_error = np.linalg.norm(
        target - sim_end_effector_position(q_actual)
    )

    q_corrected, error, reached = (
        sim_cartesian_position_correction(
            target,
            q_actual,
            q_command=q_actual,
            lock_wrist_roll=True
        )
    )

    corrected_error = np.linalg.norm(
        target - sim_end_effector_position(q_corrected)
    )

    print("Initial error (mm):", initial_error * 1000)
    print("Corrected error (mm):", corrected_error * 1000)

    assert corrected_error < initial_error

    assert np.isclose(
        q_corrected[4], q_actual[4]
    )

    assert np.all(
        q_corrected >= SIM_LOWER_LIMITS - 1e-9
    )

    assert np.all(
        q_corrected <= SIM_UPPER_LIMITS + 1e-9
    )

    test_passed(26)

    print("\nTEST 27: ITERATIVE POSITION CORRECTION")

    q_current = q_actual.copy()

    for iteration in range(100):

        q_next, error, reached = (
            sim_cartesian_position_correction(
                target,
                q_current,
                q_command=q_current,
                lock_wrist_roll=True
            )
        )

        if reached:
            break

        q_current = q_next

    final_error = np.linalg.norm(
        target - sim_end_effector_position(q_current)
    )

    print("Iterations:", iteration + 1)
    print("Initial error (mm):", initial_error * 1000)
    print("Final error (mm):", final_error * 1000)

    assert final_error <= 0.001

    test_passed(27)

    print("\nTEST 28: CORRECTION STOP CONDITION")

    q_dot_stop, error, reached = (
        sim_cartesian_correction_velocity(
            target, q_test
        )
    )

    print("Reached:", reached)
    print("Joint velocity:", q_dot_stop)

    assert reached

    assert np.allclose(
        q_dot_stop, np.zeros(SIM_DOF)
    )

    test_passed(28)

    print("\nALL 14 SIMULATION JACOBIAN TESTS PASSED")


if __name__ == "__main__":

    np.set_printoptions(
        precision=6,
        suppress=True
    )

    run_physical_jacobian_tests()
    run_sim_jacobian_tests()

    print("\nALL 28 NUMERICAL JACOBIAN TESTS PASSED")
    print("Live MuJoCo feedback validation pending.")