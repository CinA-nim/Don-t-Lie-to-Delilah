import numpy as np

from .robot_parameters import *

from .forward_kinematics import (
    forward_kinematics,
    mobile_forward_kinematics,
    base_world_velocity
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


# Extract end-effector position
def end_effector_position(q):

    T, _ = forward_kinematics(q)

    return T[:3, 3]


# Extract end-effector orientation
def end_effector_orientation(q):

    T, _ = forward_kinematics(q)

    return T[:3, :3]


# Extract mobile end-effector position
def mobile_end_effector_position(q_base, q_arm):

    T, _ = mobile_forward_kinematics(
        q_base, q_arm
    )

    return T[:3, 3]


# Extract mobile end-effector orientation
def mobile_end_effector_orientation(q_base, q_arm):

    T, _ = mobile_forward_kinematics(
        q_base, q_arm
    )

    return T[:3, :3]


# Convert skew-symmetric matrix to angular vector
def skew_to_vector(S):

    return np.array([
        S[2, 1],
        S[0, 2],
        S[1, 0]
    ])


# Calculate numerical geometric Jacobian
def numerical_geometric_jacobian(
        q,
        transformation_function,
        epsilon=1e-6):

    validate_epsilon(epsilon)

    q = np.asarray(q, dtype=float)

    # Three linear and three angular coordinates
    J = np.zeros((6, len(q)))

    # Current transformation and orientation
    T = transformation_function(q)

    R = T[:3, :3]

    for i in range(len(q)):

        q_plus = q.copy()
        q_minus = q.copy()

        # Perturb configuration variable
        q_plus[i] += epsilon
        q_minus[i] -= epsilon

        # Calculate perturbed transformations
        T_plus = transformation_function(q_plus)
        T_minus = transformation_function(q_minus)

        # Extract perturbed positions
        p_plus = T_plus[:3, 3]
        p_minus = T_minus[:3, 3]

        # Linear Jacobian column
        J[:3, i] = (
            p_plus - p_minus
        ) / (2 * epsilon)

        # Extract perturbed rotation matrices
        R_plus = T_plus[:3, :3]
        R_minus = T_minus[:3, :3]

        # Rotation matrix derivative
        R_dot = (
            R_plus - R_minus
        ) / (2 * epsilon)

        # Angular velocity skew-symmetric matrix
        S = R_dot @ R.T

        # Remove numerical asymmetry
        S = 0.5 * (S - S.T)

        # Angular Jacobian column
        J[3:, i] = skew_to_vector(S)

    return J


# Calculate arm position Jacobian (3 x 5)
def calculate_jacobian(q, epsilon=1e-6):

    q = validate_vector(q, DOF, "arm configuration")

    validate_epsilon(epsilon)

    J = np.zeros((3, DOF))

    for i in range(DOF):

        q_plus = q.copy()
        q_minus = q.copy()

        # Perturb current joint
        q_plus[i] += epsilon
        q_minus[i] -= epsilon

        # Calculate perturbed positions
        p_plus = end_effector_position(q_plus)
        p_minus = end_effector_position(q_minus)

        # Central difference approximation
        J[:, i] = (
            p_plus - p_minus
        ) / (2 * epsilon)

    return J


# Calculate arm geometric Jacobian (6 x 5)
def calculate_geometric_jacobian(
        q,
        epsilon=1e-6):

    q = validate_vector(q, DOF, "arm configuration")

    def transformation(q_arm):

        T, _ = forward_kinematics(q_arm)

        return T

    return numerical_geometric_jacobian(
        q,
        transformation,
        epsilon
    )


# Calculate mobile position Jacobian (3 x 8)
def calculate_mobile_jacobian(
        q_base,
        q_arm,
        epsilon=1e-6):

    q_base = validate_vector(
        q_base, 3, "base configuration"
    )

    q_arm = validate_vector(
        q_arm, DOF, "arm configuration"
    )

    validate_epsilon(epsilon)

    # Complete mobile configuration
    q = np.concatenate([
        q_base,
        q_arm
    ])

    J = np.zeros((3, MOBILE_DOF))

    for i in range(MOBILE_DOF):

        q_plus = q.copy()
        q_minus = q.copy()

        # Perturb configuration variable
        q_plus[i] += epsilon
        q_minus[i] -= epsilon

        # Calculate perturbed world positions
        p_plus = mobile_end_effector_position(
            q_plus[:3],
            q_plus[3:]
        )

        p_minus = mobile_end_effector_position(
            q_minus[:3],
            q_minus[3:]
        )

        # Central difference approximation
        J[:, i] = (
            p_plus - p_minus
        ) / (2 * epsilon)

    return J


# Calculate mobile geometric Jacobian (6 x 8)
def calculate_mobile_geometric_jacobian(
        q_base,
        q_arm,
        epsilon=1e-6):

    q_base = validate_vector(
        q_base, 3, "base configuration"
    )

    q_arm = validate_vector(
        q_arm, DOF, "arm configuration"
    )

    # Complete mobile configuration
    q = np.concatenate([
        q_base,
        q_arm
    ])

    def transformation(q_mobile):

        T, _ = mobile_forward_kinematics(
            q_mobile[:3],
            q_mobile[3:]
        )

        return T

    return numerical_geometric_jacobian(
        q,
        transformation,
        epsilon
    )


# Calculate arm end-effector linear velocity
def end_effector_velocity(q, q_dot):

    q_dot = validate_vector(
        q_dot, DOF, "arm velocity"
    )

    J = calculate_jacobian(q)

    return J @ q_dot


# Calculate arm end-effector linear and angular velocity
def end_effector_twist(q, q_dot):

    q_dot = validate_vector(
        q_dot, DOF, "arm velocity"
    )

    J = calculate_geometric_jacobian(q)

    return J @ q_dot


# Calculate mobile end-effector linear velocity
def mobile_end_effector_velocity(
        q_base,
        q_arm,
        q_base_dot,
        q_arm_dot):

    q_base_dot = validate_vector(
        q_base_dot, 3, "base velocity"
    )

    q_arm_dot = validate_vector(
        q_arm_dot, DOF, "arm velocity"
    )

    # Complete configuration velocity
    q_dot = np.concatenate([
        q_base_dot,
        q_arm_dot
    ])

    J = calculate_mobile_jacobian(
        q_base,
        q_arm
    )

    return J @ q_dot


# Calculate mobile linear and angular velocity
def mobile_end_effector_twist(
        q_base,
        q_arm,
        q_base_dot,
        q_arm_dot):

    q_base_dot = validate_vector(
        q_base_dot, 3, "base velocity"
    )

    q_arm_dot = validate_vector(
        q_arm_dot, DOF, "arm velocity"
    )

    q_dot = np.concatenate([
        q_base_dot,
        q_arm_dot
    ])

    J = calculate_mobile_geometric_jacobian(
        q_base,
        q_arm
    )

    return J @ q_dot


# Calculate gripper twist directly from wheel velocities
def wheel_to_end_effector_twist(
        q_base,
        q_arm,
        wheel_velocities,
        q_arm_dot):

    # Convert wheel velocities to world base velocity
    q_base_dot = base_world_velocity(
        q_base,
        wheel_velocities
    )

    return mobile_end_effector_twist(
        q_base,
        q_arm,
        q_base_dot,
        q_arm_dot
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

    # Calculate singular values
    singular_values = np.linalg.svd(
        J,
        compute_uv=False
    )

    # Calculate numerical rank
    rank = np.linalg.matrix_rank(
        J,
        tol=tolerance
    )

    # Check for rank deficiency
    singular = rank < expected_rank

    return rank, singular, singular_values


# Test Jacobian calculations
if __name__ == "__main__":

    np.set_printoptions(
        precision=6,
        suppress=True
    )

    # -----------------------------------------
    # TEST 1: HOME POSITION JACOBIAN
    # -----------------------------------------

    print("\nTEST 1: HOME POSITION JACOBIAN")

    q_home = HOME.copy()

    J_home = calculate_jacobian(q_home)

    print("\nHome joint configuration:")
    print(np.rad2deg(q_home))

    print("\nEnd-effector position:")
    print(end_effector_position(q_home))

    print("\nPosition Jacobian:")
    print(J_home)

    print("\nJacobian dimensions:")
    print(J_home.shape)

    rank, singular, values = check_singularity(
        J_home,
        expected_rank=3
    )

    print("\nJacobian rank:")
    print(rank)

    print("\nSingular configuration:")
    print(singular)

    print("\nSingular values:")
    print(values)

    assert J_home.shape == (3, DOF)

    # -----------------------------------------
    # TEST 2: ARM POSITION JACOBIAN
    # -----------------------------------------

    print("\nTEST 2: ARM POSITION JACOBIAN")

    q_test = np.deg2rad([
        30, 20, -30, 15, 0
    ])

    J_test = calculate_jacobian(q_test)

    print("\nJoint angles (degrees):")
    print(np.rad2deg(q_test))

    print("\nPosition Jacobian:")
    print(J_test)

    rank, singular, values = check_singularity(
        J_test,
        expected_rank=3
    )

    print("\nJacobian rank:")
    print(rank)

    print("\nSingular configuration:")
    print(singular)

    # Gripper rotation does not affect grasp position
    assert np.allclose(
        J_test[:, 4],
        np.zeros(3),
        atol=1e-6
    )

    assert rank == 3

    # -----------------------------------------
    # TEST 3: ARM GEOMETRIC JACOBIAN
    # -----------------------------------------

    print("\nTEST 3: ARM GEOMETRIC JACOBIAN")

    J_geo = calculate_geometric_jacobian(
        q_test
    )

    print("\nGeometric Jacobian:")
    print(J_geo)

    print("\nJacobian dimensions:")
    print(J_geo.shape)

    rank, singular, values = check_singularity(
        J_geo,
        expected_rank=5
    )

    print("\nJacobian rank:")
    print(rank)

    print("\nRank deficient:")
    print(singular)

    assert J_geo.shape == (6, DOF)

    # Verify linear Jacobian
    assert np.allclose(
        J_geo[:3, :],
        J_test,
        atol=1e-6
    )

    # -----------------------------------------
    # TEST 4: ARM END-EFFECTOR VELOCITY
    # -----------------------------------------

    print("\nTEST 4: ARM END-EFFECTOR VELOCITY")

    q_dot = np.array([
        0.1,
        0.2,
        0.1,
        0.1,
        0.5
    ])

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

    print("\nComplete twist:")
    print(twist)

    assert np.allclose(
        velocity,
        twist[:3],
        atol=1e-6
    )

    # -----------------------------------------
    # TEST 5: GRIPPER ROTATION
    # -----------------------------------------

    print("\nTEST 5: GRIPPER ROTATION")

    q_gripper_dot = np.array([
        0, 0, 0, 0, 1.0
    ])

    gripper_twist = end_effector_twist(
        q_test,
        q_gripper_dot
    )

    print("\nGripper linear velocity:")
    print(gripper_twist[:3])

    print("\nGripper angular velocity:")
    print(gripper_twist[3:])

    print("\nAngular velocity magnitude:")
    print(np.linalg.norm(gripper_twist[3:]))

    # Rotation does not change grasp position
    assert np.allclose(
        gripper_twist[:3],
        np.zeros(3),
        atol=1e-6
    )

    # Gripper rotates at 1 rad/s
    assert np.isclose(
        np.linalg.norm(gripper_twist[3:]),
        1.0,
        atol=1e-6
    )

    # Verify rotation about local X-axis
    R = end_effector_orientation(q_test)

    assert np.allclose(
        gripper_twist[3:],
        R[:, 0],
        atol=1e-6
    )

    # -----------------------------------------
    # TEST 6: MOBILE POSITION JACOBIAN
    # -----------------------------------------

    print("\nTEST 6: MOBILE POSITION JACOBIAN")

    q_base = np.array([
        0.5,
        0.3,
        np.deg2rad(30)
    ])

    J_mobile = calculate_mobile_jacobian(
        q_base,
        q_test
    )

    print("\nMobile position Jacobian:")
    print(J_mobile)

    print("\nJacobian dimensions:")
    print(J_mobile.shape)

    rank, singular, values = check_singularity(
        J_mobile,
        expected_rank=3
    )

    print("\nJacobian rank:")
    print(rank)

    print("\nSingular configuration:")
    print(singular)

    assert J_mobile.shape == (3, MOBILE_DOF)

    # Verify base X and Y translation columns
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

    # -----------------------------------------
    # TEST 7: MOBILE GEOMETRIC JACOBIAN
    # -----------------------------------------

    print("\nTEST 7: MOBILE GEOMETRIC JACOBIAN")

    J_mobile_geo = (
        calculate_mobile_geometric_jacobian(
            q_base,
            q_test
        )
    )

    print("\nMobile geometric Jacobian:")
    print(J_mobile_geo)

    print("\nJacobian dimensions:")
    print(J_mobile_geo.shape)

    rank, singular, values = check_singularity(
        J_mobile_geo,
        expected_rank=6
    )

    print("\nJacobian rank:")
    print(rank)

    print("\nRank deficient:")
    print(singular)

    assert J_mobile_geo.shape == (
        6, MOBILE_DOF
    )

    assert np.allclose(
        J_mobile_geo[:3, :],
        J_mobile,
        atol=1e-6
    )

    # -----------------------------------------
    # TEST 8: MOBILE END-EFFECTOR VELOCITY
    # -----------------------------------------

    print("\nTEST 8: MOBILE END-EFFECTOR VELOCITY")

    # World-frame base velocities
    q_base_dot = np.array([
        0.2,
        0.1,
        0.3
    ])

    mobile_velocity = (
        mobile_end_effector_velocity(
            q_base,
            q_test,
            q_base_dot,
            q_dot
        )
    )

    mobile_twist = mobile_end_effector_twist(
        q_base,
        q_test,
        q_base_dot,
        q_dot
    )

    print("\nBase velocity [xdot, ydot, psidot]:")
    print(q_base_dot)

    print("\nArm joint velocities:")
    print(q_dot)

    print("\nGripper linear velocity (m/s):")
    print(mobile_velocity)

    print("\nGripper angular velocity (rad/s):")
    print(mobile_twist[3:])

    print("\nComplete mobile twist:")
    print(mobile_twist)

    assert np.allclose(
        mobile_velocity,
        mobile_twist[:3],
        atol=1e-6
    )

    # -----------------------------------------
    # TEST 9: WHEEL-TO-GRIPPER VELOCITY
    # -----------------------------------------

    print("\nTEST 9: WHEEL-TO-GRIPPER VELOCITY")

    wheel_velocities = np.array([
        0.0,
        -3.46410162,
        3.46410162
    ])

    wheel_twist = wheel_to_end_effector_twist(
        q_base,
        q_test,
        wheel_velocities,
        q_dot
    )

    print("\nWheel velocities (rad/s):")
    print(wheel_velocities)

    print("\nGripper linear velocity:")
    print(wheel_twist[:3])

    print("\nGripper angular velocity:")
    print(wheel_twist[3:])

    # Verify wheel velocity conversion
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

    assert np.allclose(
        wheel_twist,
        expected_twist,
        atol=1e-6
    )

    # -----------------------------------------
    # TEST 10: NUMERICAL VELOCITY VERIFICATION
    # -----------------------------------------

    print("\nTEST 10: VELOCITY VERIFICATION")

    dt = 1e-6

    # Perturb base and arm configurations
    q_base_plus = q_base + q_base_dot * dt
    q_base_minus = q_base - q_base_dot * dt

    q_arm_plus = q_test + q_dot * dt
    q_arm_minus = q_test - q_dot * dt

    # Calculate perturbed transformations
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

    # Numerical linear velocity
    numerical_velocity = (
        T_plus[:3, 3] - T_minus[:3, 3]
    ) / (2 * dt)

    # Numerical angular velocity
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

    print("\nAll Jacobian tests passed.")