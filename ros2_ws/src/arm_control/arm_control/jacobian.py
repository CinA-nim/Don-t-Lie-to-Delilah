import numpy as np

from .robot_parameters import *

from .forward_kinematics import (
    forward_kinematics,
    mobile_forward_kinematics,
    base_world_velocity,
    grasp_center_transformation,
    mobile_grasp_center_transformation,
    gripper_center_offset
)


# Validate configuration or velocity vector
def validate_vector(vector, size, name):

    vector = np.asarray(vector, dtype=float)

    if vector.shape != (size,):
        raise ValueError(
            f"{name} must contain {size} values."
        )

    if not np.all(np.isfinite(vector)):
        raise ValueError(f"Invalid {name}.")

    return vector


# Validate numerical differentiation step
def validate_epsilon(epsilon):

    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Epsilon must be positive.")


# Validate gripper width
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


# Validate gripper opening velocity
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


# Select arm reference or grasp center transformation
def arm_transformation(q, gripper_width=None):

    if gripper_width is None:

        T, _ = forward_kinematics(q)

        return T

    return grasp_center_transformation(
        q,
        gripper_width
    )


# Select mobile reference or grasp center transformation
def mobile_transformation(
        q_base,
        q_arm,
        gripper_width=None):

    if gripper_width is None:

        T, _ = mobile_forward_kinematics(
            q_base,
            q_arm
        )

        return T

    return mobile_grasp_center_transformation(
        q_base,
        q_arm,
        gripper_width
    )


# Extract end-effector position
def end_effector_position(q, gripper_width=None):

    T = arm_transformation(
        q,
        gripper_width
    )

    return T[:3, 3]


# Extract end-effector orientation
def end_effector_orientation(q):

    T, _ = forward_kinematics(q)

    return T[:3, :3]


# Extract mobile end-effector position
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


# Extract mobile end-effector orientation
def mobile_end_effector_orientation(q_base, q_arm):

    T, _ = mobile_forward_kinematics(
        q_base,
        q_arm
    )

    return T[:3, :3]


# Convert skew-symmetric matrix to angular vector
def skew_to_vector(S):

    return np.array([
        S[2, 1],
        S[0, 2],
        S[1, 0]
    ])


# Calculate numerical position Jacobian
def numerical_position_jacobian(
        q,
        position_function,
        epsilon=1e-6):

    validate_epsilon(epsilon)

    q = np.asarray(q, dtype=float)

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


# Calculate numerical geometric Jacobian
def numerical_geometric_jacobian(
        q,
        transformation_function,
        epsilon=1e-6):

    validate_epsilon(epsilon)

    q = np.asarray(q, dtype=float)

    # Three linear and three angular coordinates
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

        # Linear Jacobian column
        p_plus = T_plus[:3, 3]
        p_minus = T_minus[:3, 3]

        J[:3, i] = (
            p_plus - p_minus
        ) / (2 * epsilon)

        # Rotation matrix derivative
        R_plus = T_plus[:3, :3]
        R_minus = T_minus[:3, :3]

        R_dot = (
            R_plus - R_minus
        ) / (2 * epsilon)

        # Angular velocity in the reference frame
        S = R_dot @ R.T

        # Remove numerical asymmetry
        S = 0.5 * (S - S.T)

        J[3:, i] = skew_to_vector(S)

    return J


# Calculate arm position Jacobian (3 x 5)
def calculate_jacobian(
        q,
        epsilon=1e-6,
        gripper_width=None):

    q = validate_vector(
        q,
        DOF,
        "arm configuration"
    )

    gripper_width = validate_width(
        gripper_width
    )

    def position(q_arm):

        return end_effector_position(
            q_arm,
            gripper_width
        )

    return numerical_position_jacobian(
        q,
        position,
        epsilon
    )


# Calculate arm geometric Jacobian (6 x 5)
def calculate_geometric_jacobian(
        q,
        epsilon=1e-6,
        gripper_width=None):

    q = validate_vector(
        q,
        DOF,
        "arm configuration"
    )

    gripper_width = validate_width(
        gripper_width
    )

    def transformation(q_arm):

        return arm_transformation(
            q_arm,
            gripper_width
        )

    return numerical_geometric_jacobian(
        q,
        transformation,
        epsilon
    )


# Calculate mobile position Jacobian (3 x 8)
def calculate_mobile_jacobian(
        q_base,
        q_arm,
        epsilon=1e-6,
        gripper_width=None):

    q_base = validate_vector(
        q_base,
        3,
        "base configuration"
    )

    q_arm = validate_vector(
        q_arm,
        DOF,
        "arm configuration"
    )

    gripper_width = validate_width(
        gripper_width
    )

    q = np.concatenate([
        q_base,
        q_arm
    ])

    def position(q_mobile):

        return mobile_end_effector_position(
            q_mobile[:3],
            q_mobile[3:],
            gripper_width
        )

    return numerical_position_jacobian(
        q,
        position,
        epsilon
    )


# Calculate mobile geometric Jacobian (6 x 8)
def calculate_mobile_geometric_jacobian(
        q_base,
        q_arm,
        epsilon=1e-6,
        gripper_width=None):

    q_base = validate_vector(
        q_base,
        3,
        "base configuration"
    )

    q_arm = validate_vector(
        q_arm,
        DOF,
        "arm configuration"
    )

    gripper_width = validate_width(
        gripper_width
    )

    q = np.concatenate([
        q_base,
        q_arm
    ])

    def transformation(q_mobile):

        return mobile_transformation(
            q_mobile[:3],
            q_mobile[3:],
            gripper_width
        )

    return numerical_geometric_jacobian(
        q,
        transformation,
        epsilon
    )


# Calculate grasp center derivative with respect to width
def gripper_width_jacobian(q):

    q = validate_vector(
        q,
        DOF,
        "arm configuration"
    )

    R = end_effector_orientation(q)

    # Single moving finger shifts the center by half
    # the change in opening width
    return 0.5 * R[:, 1]


# Calculate world grasp center derivative with respect to width
def mobile_gripper_width_jacobian(q_base, q_arm):

    q_base = validate_vector(
        q_base,
        3,
        "base configuration"
    )

    q_arm = validate_vector(
        q_arm,
        DOF,
        "arm configuration"
    )

    R = mobile_end_effector_orientation(
        q_base,
        q_arm
    )

    return 0.5 * R[:, 1]


# Calculate arm grasp Jacobian including width (3 x 6)
def calculate_grasp_jacobian(
        q,
        gripper_width,
        epsilon=1e-6):

    gripper_width = validate_width(
        gripper_width
    )

    if gripper_width is None:
        raise ValueError("Gripper width is required.")

    J_arm = calculate_jacobian(
        q,
        epsilon=epsilon,
        gripper_width=gripper_width
    )

    J_width = gripper_width_jacobian(q)

    return np.column_stack([
        J_arm,
        J_width
    ])


# Calculate arm grasp geometric Jacobian (6 x 6)
def calculate_grasp_geometric_jacobian(
        q,
        gripper_width,
        epsilon=1e-6):

    gripper_width = validate_width(
        gripper_width
    )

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

    return np.column_stack([
        J_arm,
        J_width
    ])


# Calculate mobile grasp Jacobian including width (3 x 9)
def calculate_mobile_grasp_jacobian(
        q_base,
        q_arm,
        gripper_width,
        epsilon=1e-6):

    gripper_width = validate_width(
        gripper_width
    )

    if gripper_width is None:
        raise ValueError("Gripper width is required.")

    J_mobile = calculate_mobile_jacobian(
        q_base,
        q_arm,
        epsilon=epsilon,
        gripper_width=gripper_width
    )

    J_width = mobile_gripper_width_jacobian(
        q_base,
        q_arm
    )

    return np.column_stack([
        J_mobile,
        J_width
    ])


# Calculate mobile grasp geometric Jacobian (6 x 9)
def calculate_mobile_grasp_geometric_jacobian(
        q_base,
        q_arm,
        gripper_width,
        epsilon=1e-6):

    gripper_width = validate_width(
        gripper_width
    )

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
            q_base,
            q_arm
        ),
        np.zeros(3)
    ])

    return np.column_stack([
        J_mobile,
        J_width
    ])


# Calculate arm end-effector linear velocity
def end_effector_velocity(
        q,
        q_dot,
        gripper_width=None,
        width_dot=0.0):

    q_dot = validate_vector(
        q_dot,
        DOF,
        "arm velocity"
    )

    gripper_width = validate_width(
        gripper_width
    )

    width_dot = validate_width_velocity(
        gripper_width,
        width_dot
    )

    J = calculate_jacobian(
        q,
        gripper_width=gripper_width
    )

    velocity = J @ q_dot

    if gripper_width is not None:

        velocity += (
            gripper_width_jacobian(q)
            * width_dot
        )

    return velocity


# Calculate arm end-effector linear and angular velocity
def end_effector_twist(
        q,
        q_dot,
        gripper_width=None,
        width_dot=0.0):

    q_dot = validate_vector(
        q_dot,
        DOF,
        "arm velocity"
    )

    gripper_width = validate_width(
        gripper_width
    )

    width_dot = validate_width_velocity(
        gripper_width,
        width_dot
    )

    J = calculate_geometric_jacobian(
        q,
        gripper_width=gripper_width
    )

    twist = J @ q_dot

    if gripper_width is not None:

        twist[:3] += (
            gripper_width_jacobian(q)
            * width_dot
        )

    return twist


# Calculate mobile end-effector linear velocity
def mobile_end_effector_velocity(
        q_base,
        q_arm,
        q_base_dot,
        q_arm_dot,
        gripper_width=None,
        width_dot=0.0):

    q_base_dot = validate_vector(
        q_base_dot,
        3,
        "base velocity"
    )

    q_arm_dot = validate_vector(
        q_arm_dot,
        DOF,
        "arm velocity"
    )

    gripper_width = validate_width(
        gripper_width
    )

    width_dot = validate_width_velocity(
        gripper_width,
        width_dot
    )

    q_dot = np.concatenate([
        q_base_dot,
        q_arm_dot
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
                q_base,
                q_arm
            ) * width_dot
        )

    return velocity


# Calculate mobile linear and angular velocity
def mobile_end_effector_twist(
        q_base,
        q_arm,
        q_base_dot,
        q_arm_dot,
        gripper_width=None,
        width_dot=0.0):

    q_base_dot = validate_vector(
        q_base_dot,
        3,
        "base velocity"
    )

    q_arm_dot = validate_vector(
        q_arm_dot,
        DOF,
        "arm velocity"
    )

    gripper_width = validate_width(
        gripper_width
    )

    width_dot = validate_width_velocity(
        gripper_width,
        width_dot
    )

    q_dot = np.concatenate([
        q_base_dot,
        q_arm_dot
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
                q_base,
                q_arm
            ) * width_dot
        )

    return twist


# Calculate gripper twist directly from wheel velocities
def wheel_to_end_effector_twist(
        q_base,
        q_arm,
        wheel_velocities,
        q_arm_dot,
        gripper_width=None,
        width_dot=0.0):

    q_base_dot = base_world_velocity(
        q_base,
        wheel_velocities
    )

    return mobile_end_effector_twist(
        q_base,
        q_arm,
        q_base_dot,
        q_arm_dot,
        gripper_width=gripper_width,
        width_dot=width_dot
    )


# Check Jacobian rank and singularity
def check_singularity(
        J,
        expected_rank=None,
        tolerance=1e-6):

    J = np.asarray(J, dtype=float)

    if J.ndim != 2:
        raise ValueError("Expected a Jacobian matrix.")

    if not np.all(np.isfinite(J)):
        raise ValueError("Invalid Jacobian matrix.")

    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Invalid rank tolerance.")

    if expected_rank is None:
        expected_rank = min(J.shape)

    if (
        expected_rank < 0
        or expected_rank > min(J.shape)
    ):
        raise ValueError("Invalid expected rank.")

    singular_values = np.linalg.svd(
        J,
        compute_uv=False
    )

    rank = np.linalg.matrix_rank(
        J,
        tol=tolerance
    )

    singular = rank < expected_rank

    return rank, singular, singular_values


# Test Jacobian calculations
if __name__ == "__main__":

    np.set_printoptions(
        precision=6,
        suppress=True
    )

    q_home = HOME.copy()

    q_test = np.deg2rad([
        30,
        20,
        -30,
        15,
        0
    ])

    q_dot = np.array([
        0.1,
        0.2,
        0.1,
        0.1,
        0.5
    ])

    q_base = np.array([
        0.5,
        0.3,
        np.deg2rad(30)
    ])

    q_base_dot = np.array([
        0.2,
        0.1,
        0.3
    ])

    # Test 1: Home position Jacobian
    print("\nTEST 1: HOME POSITION JACOBIAN")

    J_home = calculate_jacobian(q_home)

    rank, singular, values = check_singularity(
        J_home,
        expected_rank=3
    )

    print("\nHome end-effector position (m):")
    print(end_effector_position(q_home))

    print("\nPosition Jacobian:")
    print(J_home)

    print("\nJacobian dimensions:")
    print(J_home.shape)

    print("\nJacobian rank:")
    print(rank)

    print("\nSingular configuration:")
    print(singular)

    print("\nSingular values:")
    print(values)

    expected_home_jacobian = np.array([
        [0.0, 0.0, 0.140, 0.0, 0.0],
        [0.105, 0.0, 0.0, 0.0, 0.0],
        [0.0, -0.065, -0.180, -0.180, 0.0]
    ])

    # Shoulder lift also rotates the vertical link
    expected_home_jacobian[0, 1] = 0.140

    assert J_home.shape == (3, DOF)

    assert np.allclose(
        J_home,
        expected_home_jacobian,
        atol=1e-6
    )

    print("\nTEST 1 PASSED")

    # Test 2: Arm position Jacobian
    print("\nTEST 2: ARM POSITION JACOBIAN")

    J_test = calculate_jacobian(q_test)

    rank, singular, values = check_singularity(
        J_test,
        expected_rank=3
    )

    print("\nJoint angles (degrees):")
    print(np.rad2deg(q_test))

    print("\nPosition Jacobian:")
    print(J_test)

    print("\nJacobian rank:")
    print(rank)

    print("\nSingular configuration:")
    print(singular)

    # Wrist roll does not move the axial reference
    assert np.allclose(
        J_test[:, 4],
        np.zeros(3),
        atol=1e-6
    )

    assert rank == 3

    print("\nTEST 2 PASSED")

    # Test 3: Arm geometric Jacobian
    print("\nTEST 3: ARM GEOMETRIC JACOBIAN")

    J_geo = calculate_geometric_jacobian(
        q_test
    )

    rank, singular, values = check_singularity(
        J_geo,
        expected_rank=5
    )

    print("\nGeometric Jacobian:")
    print(J_geo)

    print("\nJacobian dimensions:")
    print(J_geo.shape)

    print("\nJacobian rank:")
    print(rank)

    print("\nRank deficient:")
    print(singular)

    assert J_geo.shape == (6, DOF)

    assert np.allclose(
        J_geo[:3, :],
        J_test,
        atol=1e-6
    )

    assert rank == 5

    print("\nTEST 3 PASSED")

    # Test 4: Arm end-effector velocity
    print("\nTEST 4: ARM END-EFFECTOR VELOCITY")

    velocity = end_effector_velocity(
        q_test,
        q_dot
    )

    twist = end_effector_twist(
        q_test,
        q_dot
    )

    print("\nJoint velocities (rad/s):")
    print(q_dot)

    print("\nLinear velocity (m/s):")
    print(velocity)

    print("\nAngular velocity (rad/s):")
    print(twist[3:])

    assert np.allclose(
        velocity,
        twist[:3],
        atol=1e-6
    )

    print("\nTEST 4 PASSED")

    # Test 5: Wrist rotation
    print("\nTEST 5: GRIPPER ROTATION")

    q_gripper_dot = np.array([
        0,
        0,
        0,
        0,
        1.0
    ])

    gripper_twist = end_effector_twist(
        q_test,
        q_gripper_dot
    )

    R = end_effector_orientation(q_test)

    print("\nReference linear velocity (m/s):")
    print(gripper_twist[:3])

    print("\nAngular velocity (rad/s):")
    print(gripper_twist[3:])

    assert np.allclose(
        gripper_twist[:3],
        np.zeros(3),
        atol=1e-6
    )

    assert np.isclose(
        np.linalg.norm(gripper_twist[3:]),
        1.0,
        atol=1e-6
    )

    assert np.allclose(
        gripper_twist[3:],
        R[:, 0],
        atol=1e-6
    )

    print("\nTEST 5 PASSED")

    # Test 6: Mobile position Jacobian
    print("\nTEST 6: MOBILE POSITION JACOBIAN")

    J_mobile = calculate_mobile_jacobian(
        q_base,
        q_test
    )

    rank, singular, values = check_singularity(
        J_mobile,
        expected_rank=3
    )

    print("\nMobile position Jacobian:")
    print(J_mobile)

    print("\nJacobian dimensions:")
    print(J_mobile.shape)

    print("\nJacobian rank:")
    print(rank)

    assert J_mobile.shape == (
        3,
        MOBILE_DOF
    )

    assert np.allclose(
        J_mobile[:, :2],
        np.array([
            [1, 0],
            [0, 1],
            [0, 0]
        ]),
        atol=1e-6
    )

    assert rank == 3

    print("\nTEST 6 PASSED")

    # Test 7: Mobile geometric Jacobian
    print("\nTEST 7: MOBILE GEOMETRIC JACOBIAN")

    J_mobile_geo = (
        calculate_mobile_geometric_jacobian(
            q_base,
            q_test
        )
    )

    rank, singular, values = check_singularity(
        J_mobile_geo,
        expected_rank=6
    )

    print("\nMobile geometric Jacobian:")
    print(J_mobile_geo)

    print("\nJacobian dimensions:")
    print(J_mobile_geo.shape)

    print("\nJacobian rank:")
    print(rank)

    print("\nRank deficient:")
    print(singular)

    assert J_mobile_geo.shape == (
        6,
        MOBILE_DOF
    )

    assert np.allclose(
        J_mobile_geo[:3, :],
        J_mobile,
        atol=1e-6
    )

    assert rank == 6

    print("\nTEST 7 PASSED")

    # Test 8: Mobile end-effector velocity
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

    print("\nBase velocity:")
    print(q_base_dot)

    print("\nLinear velocity (m/s):")
    print(mobile_velocity)

    print("\nAngular velocity (rad/s):")
    print(mobile_twist[3:])

    assert np.allclose(
        mobile_velocity,
        mobile_twist[:3],
        atol=1e-6
    )

    print("\nTEST 8 PASSED")

    # Test 9: Wheel-to-gripper velocity
    print("\nTEST 9: WHEEL-TO-GRIPPER VELOCITY")

    wheel_velocities = np.array([
        0.0,
        -4.075414,
        4.075414
    ])

    wheel_twist = wheel_to_end_effector_twist(
        q_base,
        q_test,
        wheel_velocities,
        q_dot
    )

    base_dot = base_world_velocity(
        q_base,
        wheel_velocities
    )

    expected_twist = mobile_end_effector_twist(
        q_base,
        q_test,
        base_dot,
        q_dot
    )

    print("\nWheel velocities (rad/s):")
    print(wheel_velocities)

    print("\nLinear velocity (m/s):")
    print(wheel_twist[:3])

    print("\nAngular velocity (rad/s):")
    print(wheel_twist[3:])

    assert np.allclose(
        wheel_twist,
        expected_twist,
        atol=1e-6
    )

    print("\nTEST 9 PASSED")

    # Test 10: Numerical velocity verification
    print("\nTEST 10: VELOCITY VERIFICATION")

    dt = 1e-6

    q_base_plus = q_base + q_base_dot * dt
    q_base_minus = q_base - q_base_dot * dt

    q_arm_plus = q_test + q_dot * dt
    q_arm_minus = q_test - q_dot * dt

    T_plus, _ = mobile_forward_kinematics(
        q_base_plus,
        q_arm_plus
    )

    T_minus, _ = mobile_forward_kinematics(
        q_base_minus,
        q_arm_minus
    )

    T_current, _ = mobile_forward_kinematics(
        q_base,
        q_test
    )

    numerical_velocity = (
        T_plus[:3, 3] - T_minus[:3, 3]
    ) / (2 * dt)

    R_dot = (
        T_plus[:3, :3] - T_minus[:3, :3]
    ) / (2 * dt)

    S = R_dot @ T_current[:3, :3].T

    S = 0.5 * (S - S.T)

    numerical_angular_velocity = skew_to_vector(S)

    numerical_twist = np.concatenate([
        numerical_velocity,
        numerical_angular_velocity
    ])

    print("\nJacobian twist:")
    print(mobile_twist)

    print("\nNumerical twist:")
    print(numerical_twist)

    print("\nLinear velocity error (m/s):")
    print(np.linalg.norm(
        mobile_twist[:3] - numerical_twist[:3]
    ))

    print("\nAngular velocity error (rad/s):")
    print(np.linalg.norm(
        mobile_twist[3:] - numerical_twist[3:]
    ))

    assert np.allclose(
        mobile_twist,
        numerical_twist,
        atol=1e-6
    )

    print("\nTEST 10 PASSED")

    # Test 11: Width-dependent grasp center Jacobian
    print("\nTEST 11: GRASP CENTER JACOBIAN")

    object_width = 0.040

    J_grasp = calculate_jacobian(
        q_test,
        gripper_width=object_width
    )

    offset = (
        object_width - GRIPPER_CLOSED_WIDTH
    ) / 2

    R = end_effector_orientation(q_test)

    # Wrist rotation moves the offset grasp center
    expected_roll_column = np.cross(
        R[:, 0],
        offset * R[:, 1]
    )

    print("\nGrasp center Jacobian:")
    print(J_grasp)

    print("\nWrist roll column:")
    print(J_grasp[:, 4])

    print("\nExpected wrist roll column:")
    print(expected_roll_column)

    assert np.allclose(
        J_grasp[:, 4],
        expected_roll_column,
        atol=1e-6
    )

    assert np.isclose(
        np.linalg.norm(J_grasp[:, 4]),
        offset,
        atol=1e-6
    )

    print("\nTEST 11 PASSED")

    # Test 12: Gripper opening and closing velocity
    print("\nTEST 12: GRIPPER WIDTH VELOCITY")

    width_dot = 0.020

    zero_arm_velocity = np.zeros(DOF)

    opening_velocity = end_effector_velocity(
        HOME,
        zero_arm_velocity,
        gripper_width=object_width,
        width_dot=width_dot
    )

    expected_opening_velocity = np.array([
        0.0,
        0.010,
        0.0
    ])

    print("\nOpening velocity (m/s):")
    print(opening_velocity)

    print("\nExpected velocity (m/s):")
    print(expected_opening_velocity)

    assert np.allclose(
        opening_velocity,
        expected_opening_velocity,
        atol=1e-6
    )

    closing_velocity = end_effector_velocity(
        HOME,
        zero_arm_velocity,
        gripper_width=object_width,
        width_dot=-width_dot
    )

    assert np.allclose(
        closing_velocity,
        -expected_opening_velocity,
        atol=1e-6
    )

    print("\nTEST 12 PASSED")

    # Test 13: Augmented grasp Jacobians
    print("\nTEST 13: AUGMENTED GRASP JACOBIANS")

    J_arm_grasp = calculate_grasp_jacobian(
        q_test,
        object_width
    )

    J_arm_grasp_geo = (
        calculate_grasp_geometric_jacobian(
            q_test,
            object_width
        )
    )

    J_mobile_grasp = calculate_mobile_grasp_jacobian(
        q_base,
        q_test,
        object_width
    )

    J_mobile_grasp_geo = (
        calculate_mobile_grasp_geometric_jacobian(
            q_base,
            q_test,
            object_width
        )
    )

    print("\nArm grasp Jacobian dimensions:")
    print(J_arm_grasp.shape)

    print("\nArm grasp geometric Jacobian dimensions:")
    print(J_arm_grasp_geo.shape)

    print("\nMobile grasp Jacobian dimensions:")
    print(J_mobile_grasp.shape)

    print("\nMobile grasp geometric Jacobian dimensions:")
    print(J_mobile_grasp_geo.shape)

    assert J_arm_grasp.shape == (3, DOF + 1)

    assert J_arm_grasp_geo.shape == (6, DOF + 1)

    assert J_mobile_grasp.shape == (
        3,
        MOBILE_DOF + 1
    )

    assert J_mobile_grasp_geo.shape == (
        6,
        MOBILE_DOF + 1
    )

    assert np.allclose(
        J_arm_grasp_geo[:3, :],
        J_arm_grasp,
        atol=1e-6
    )

    assert np.allclose(
        J_mobile_grasp_geo[:3, :],
        J_mobile_grasp,
        atol=1e-6
    )

    # Changing width does not rotate the gripper frame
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

    print("\nTEST 13 PASSED")

    # Test 14: Complete grasp center velocity
    print("\nTEST 14: COMPLETE GRASP CENTER VELOCITY")

    grasp_twist = mobile_end_effector_twist(
        q_base,
        q_test,
        q_base_dot,
        q_dot,
        gripper_width=object_width,
        width_dot=width_dot
    )

    complete_velocity = np.concatenate([
        q_base_dot,
        q_dot,
        [width_dot]
    ])

    expected_twist = (
        J_mobile_grasp_geo @ complete_velocity
    )

    assert np.allclose(
        grasp_twist,
        expected_twist,
        atol=1e-6
    )

    # Verify simultaneous base, arm and width changes
    T_plus = mobile_grasp_center_transformation(
        q_base_plus,
        q_arm_plus,
        object_width + width_dot * dt
    )

    T_minus = mobile_grasp_center_transformation(
        q_base_minus,
        q_arm_minus,
        object_width - width_dot * dt
    )

    T_current = mobile_grasp_center_transformation(
        q_base,
        q_test,
        object_width
    )

    numerical_velocity = (
        T_plus[:3, 3] - T_minus[:3, 3]
    ) / (2 * dt)

    R_dot = (
        T_plus[:3, :3] - T_minus[:3, :3]
    ) / (2 * dt)

    S = R_dot @ T_current[:3, :3].T

    S = 0.5 * (S - S.T)

    numerical_twist = np.concatenate([
        numerical_velocity,
        skew_to_vector(S)
    ])

    print("\nCalculated grasp center twist:")
    print(grasp_twist)

    print("\nNumerical grasp center twist:")
    print(numerical_twist)

    print("\nLinear velocity error (m/s):")
    print(np.linalg.norm(
        grasp_twist[:3] - numerical_twist[:3]
    ))

    print("\nAngular velocity error (rad/s):")
    print(np.linalg.norm(
        grasp_twist[3:] - numerical_twist[3:]
    ))

    assert np.allclose(
        grasp_twist,
        numerical_twist,
        atol=1e-6
    )

    print("\nTEST 14 PASSED")

    print("\nALL 14 JACOBIAN TESTS PASSED")