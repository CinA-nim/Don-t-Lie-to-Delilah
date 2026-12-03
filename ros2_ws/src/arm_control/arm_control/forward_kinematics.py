import numpy as np
from .robot_parameters import *


# Robotic arm forward kinematics
def forward_kinematics(q):

    q = np.asarray(q, dtype=float)

    if q.shape != (DOF,):
        raise ValueError("Five joint angles are required.")

    if not np.all(np.isfinite(q)):
        raise ValueError("Invalid joint angles.")

    # Joint angles in radians
    t2, t3, t4, t5, t6 = q

    # Sine and cosine values
    c2, s2 = np.cos(t2), np.sin(t2)
    c3, s3 = np.cos(t3), np.sin(t3)
    c4, s4 = np.cos(t4), np.sin(t4)
    c5, s5 = np.cos(t5), np.sin(t5)
    c6, s6 = np.cos(t6), np.sin(t6)

    # Transformation from frame 0 to 1
    T01 = np.array([
        [1, 0, 0, L0x],
        [0, 1, 0, 0],
        [0, 0, 1, L0z],
        [0, 0, 0, 1]
    ])

    # Transformation from frame 1 to 2
    T12 = np.array([
        [1, 0, 0, L1x],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])

    # Transformation from frame 2 to 3
    T23 = np.array([
        [c2, -s2, 0, L2x],
        [s2,  c2, 0, 0],
        [0,   0,  1, L2z],
        [0,   0,  0, 1]
    ])

    # Transformation from frame 3 to 4
    T34 = np.array([
        [c3,  0, s3, -L3x],
        [0,   1, 0,   0],
        [-s3, 0, c3,  0],
        [0,   0, 0,   1]
    ])

    # Transformation from frame 4 to 5
    T45 = np.array([
        [c4,  0, s4, 0],
        [0,   1, 0,  0],
        [-s4, 0, c4, L4z],
        [0,   0, 0,  1]
    ])

    # Transformation from frame 5 to 6
    T56 = np.array([
        [c5,  0, s5, L5x],
        [0,   1, 0,  0],
        [-s5, 0, c5, 0],
        [0,   0, 0,  1]
    ])

    # Gripper rotation about local X-axis
    T6g = np.array([
        [1, 0,   0,  Lg],
        [0, c6, -s6, 0],
        [0, s6,  c6, 0],
        [0, 0,   0,  1]
    ])

    # Individual transformation matrices
    transforms = [
        T01, T12, T23, T34,
        T45, T56, T6g
    ]

    T = np.eye(4)

    positions = [T[:3, 3].copy()]

    # Calculate cumulative transformations
    for Ti in transforms:

        T = T @ Ti

        positions.append(T[:3, 3].copy())

    return T, np.array(positions)


# End-effector position relative to base
def end_effector_position(q):

    T, _ = forward_kinematics(q)

    return T[:3, 3]


# End-effector orientation relative to base
def end_effector_orientation(q):

    T, _ = forward_kinematics(q)

    return T[:3, :3]


# Three-wheel omnidirectional kinematic matrix
def wheel_kinematic_matrix():

    r = WHEEL_RADIUS
    L = BASE_RADIUS

    angles = np.asarray(WHEEL_ANGLES, dtype=float)

    if not np.isfinite(r) or r <= 0:
        raise ValueError("Invalid wheel radius.")

    if not np.isfinite(L) or L <= 0:
        raise ValueError("Invalid base radius.")

    if angles.shape != (NUM_WHEELS,):
        raise ValueError("Invalid wheel configuration.")

    if not np.all(np.isfinite(angles)):
        raise ValueError("Invalid wheel angles.")

    # Maps base velocity to wheel velocities
    J = (1 / r) * np.column_stack([
        -np.sin(angles),
         np.cos(angles),
         np.full(NUM_WHEELS, L)
    ])

    if np.linalg.matrix_rank(J) < 3:
        raise ValueError("Invalid wheel configuration.")

    return J


# Calculate base velocity from wheel velocities
def base_forward_kinematics(wheel_velocities):

    wheel_velocities = np.asarray(
        wheel_velocities, dtype=float
    )

    if wheel_velocities.shape != (NUM_WHEELS,):
        raise ValueError("Three wheel velocities are required.")

    if not np.all(np.isfinite(wheel_velocities)):
        raise ValueError("Invalid wheel velocities.")

    J = wheel_kinematic_matrix()

    # Returns [vx, vy, omega]
    return np.linalg.solve(J, wheel_velocities)


# Mobile base transformation matrix
def base_transformation(q_base):

    q_base = np.asarray(q_base, dtype=float)

    if q_base.shape != (3,):
        raise ValueError("Expected [x, y, heading].")

    if not np.all(np.isfinite(q_base)):
        raise ValueError("Invalid base configuration.")

    x_b, y_b, psi = q_base

    c = np.cos(psi)
    s = np.sin(psi)

    # Pose of frame 0 relative to world frame
    T_W0 = np.array([
        [c, -s, 0, x_b],
        [s,  c, 0, y_b],
        [0,  0, 1, 0],
        [0,  0, 0, 1]
    ])

    return T_W0


# Base velocity relative to world frame
def base_world_velocity(q_base, wheel_velocities):

    T_W0 = base_transformation(q_base)

    local_velocity = base_forward_kinematics(
        wheel_velocities
    )

    R = T_W0[:3, :3]

    return R @ local_velocity


# Complete mobile manipulator forward kinematics
def mobile_forward_kinematics(q_base, q_arm):

    # Base pose relative to world frame
    T_W0 = base_transformation(q_base)

    # Gripper pose relative to mobile base
    T_0g, positions = forward_kinematics(q_arm)

    # Complete transformation matrix
    T_Wg = T_W0 @ T_0g

    # Convert frame positions to homogeneous coordinates
    positions_h = np.column_stack([
        positions,
        np.ones(len(positions))
    ])

    # Transform frame positions into world coordinates
    world_positions = (
        T_W0 @ positions_h.T
    ).T[:, :3]

    return T_Wg, world_positions


# End-effector position relative to world frame
def mobile_end_effector_position(q_base, q_arm):

    T, _ = mobile_forward_kinematics(
        q_base, q_arm
    )

    return T[:3, 3]


# End-effector orientation relative to world frame
def mobile_end_effector_orientation(q_base, q_arm):

    T, _ = mobile_forward_kinematics(
        q_base, q_arm
    )

    return T[:3, :3]


# Test forward kinematics
if __name__ == "__main__":

    np.set_printoptions(precision=6, suppress=True)

    # Test 1: Arm forward kinematics
    print("\nTEST 1: ARM FORWARD KINEMATICS")

    q = HOME.copy()

    T, positions = forward_kinematics(q)

    print("\nJoint angles (degrees):")
    print(np.rad2deg(q))

    print("\nFinal transformation matrix:")
    print(T)

    print("\nEnd-effector position:")
    print(end_effector_position(q))

    print("\nFrame positions:")
    print(positions)

    # Test 2: Gripper rotation
    print("\nTEST 2: GRIPPER ROTATION")

    q_rotated = q.copy()

    q_rotated[4] = np.deg2rad(90)

    T_rotated, _ = forward_kinematics(q_rotated)

    print("\nGripper rotation (degrees):")
    print(np.rad2deg(q_rotated[4]))

    print("\nGripper orientation:")
    print(T_rotated[:3, :3])

    print("\nGripper position:")
    print(T_rotated[:3, 3])

    # Gripper roll should not change axial grasp position
    assert np.allclose(
        T_rotated[:3, 3],
        T[:3, 3]
    )

    # Verify full 360-degree rotation
    q_full = q.copy()
    q_full[4] = 2 * np.pi

    T_full, _ = forward_kinematics(q_full)

    assert np.allclose(T_full, T)

    # Test 3: Wheel forward kinematics
    print("\nTEST 3: WHEEL FORWARD KINEMATICS")

    wheel_velocities = np.array([
        0.0,
        -3.46410162,
        3.46410162
    ])

    base_velocity = base_forward_kinematics(
        wheel_velocities
    )

    print("\nWheel velocities (rad/s):")
    print(wheel_velocities)

    print("\nBase velocity [vx, vy, omega]:")
    print(base_velocity)

    # Test 4: Mobile base transformation
    print("\nTEST 4: MOBILE BASE TRANSFORMATION")

    q_base = np.array([
        0.5,
        0.3,
        np.deg2rad(30)
    ])

    T_W0 = base_transformation(q_base)

    print("\nBase transformation matrix:")
    print(T_W0)

    # Test 5: Complete mobile manipulator
    print("\nTEST 5: MOBILE MANIPULATOR")

    T_Wg, world_positions = (
        mobile_forward_kinematics(q_base, q)
    )

    print("\nComplete transformation matrix:")
    print(T_Wg)

    print("\nGripper world position:")
    print(T_Wg[:3, 3])

    print("\nWorld frame positions:")
    print(world_positions)

    # Test 6: Base world velocity
    print("\nTEST 6: BASE WORLD VELOCITY")

    print(base_world_velocity(
        q_base,
        wheel_velocities
    ))

    # Verify combined transformations
    assert np.allclose(
        T_Wg,
        T_W0 @ T
    )

    # Verify wheel kinematics
    assert np.allclose(
        wheel_kinematic_matrix() @ base_velocity,
        wheel_velocities
    )

    # Verify zero base configuration
    T_home, _ = mobile_forward_kinematics(
        BASE_HOME,
        HOME
    )

    assert np.allclose(T_home, T)

    print("\nAll forward kinematics tests passed.")