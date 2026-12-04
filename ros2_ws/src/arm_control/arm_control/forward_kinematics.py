import numpy as np
from .robot_parameters import *

#Arm Forward kinematics using Denavit-Hartenberg convention
def forward_kinematics(q, check_limits=False):

    q = np.asarray(q, dtype=float)

    if q.shape != (DOF,):
        raise ValueError("Five joint angles are required.")

    if not np.all(np.isfinite(q)):
        raise ValueError("Invalid joint angles.")

    # Optional physical joint limit validation
    if check_limits:

        if np.any(q < LOWER_LIMITS - 1e-9):
            raise ValueError("Joint angle below lower limit.")

        if np.any(q > UPPER_LIMITS + 1e-9):
            raise ValueError("Joint angle above upper limit.")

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
    # Shoulder pan about local Z-axis
    T23 = np.array([
        [c2, -s2, 0, L2x * c2],
        [s2,  c2, 0, L2x * s2],
        [0,    0, 1, L2z],
        [0,    0, 0, 1]
    ])

    # Transformation from frame 3 to 4
    # Shoulder lift about local Y-axis
    T34 = np.array([
        [c3,  0, s3, -L3x * c3],
        [0,   1, 0,   0],
        [-s3, 0, c3,  L3x * s3],
        [0,   0, 0,   1]
    ])

    # Transformation from frame 4 to 5
    # Elbow flex about local Y-axis
    T45 = np.array([
        [c4,  0, s4, L4z * s4],
        [0,   1, 0,  0],
        [-s4, 0, c4, L4z * c4],
        [0,   0, 0,  1]
    ])

    # Transformation from frame 5 to 6
    # Wrist flex about local Y-axis
    T56 = np.array([
        [c5,  0, s5,  L5x * c5],
        [0,   1, 0,   0],
        [-s5, 0, c5, -L5x * s5],
        [0,   0, 0,   1]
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
        T01,
        T12,
        T23,
        T34,
        T45,
        T56,
        T6g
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


#Single moving finger grasp center position relative to base
def gripper_center_offset(width):

    width = float(width)

    if not np.isfinite(width):
        raise ValueError("Invalid gripper width.")

    if width < GRIPPER_CLOSED_WIDTH - 1e-9:
        raise ValueError("Gripper width below minimum.")

    if width > GRIPPER_OPEN_WIDTH + 1e-9:
        raise ValueError("Gripper width above maximum.")

    width = np.clip(
        width,
        GRIPPER_CLOSED_WIDTH,
        GRIPPER_OPEN_WIDTH
    )

    # Estimated midpoint shift for one moving finger
    # Positive Y matches the current URDF approximation
    offset = (width - GRIPPER_CLOSED_WIDTH) / 2

    return np.array([
        0.0,
        offset,
        0.0
    ])


# Grasp center transformation relative to base
def grasp_center_transformation(q, width):

    T, _ = forward_kinematics(q)

    offset = gripper_center_offset(width)

    T_offset = np.eye(4)

    T_offset[:3, 3] = offset

    return T @ T_offset


# Grasp center position relative to base
def grasp_center_position(q, width):

    T = grasp_center_transformation(q, width)

    return T[:3, 3]

#Omnidirectional wheel kinematics based on the following reference:
def wheel_kinematic_matrix():

    r = WHEEL_RADIUS

    # Distance from base center to wheel center
    L = BASE_RADIUS

    angles = np.asarray(
        WHEEL_ANGLES,
        dtype=float
    )

    if not np.isfinite(r) or r <= 0:
        raise ValueError("Invalid wheel radius.")

    if not np.isfinite(L) or L <= 0:
        raise ValueError("Invalid wheel center distance.")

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
        wheel_velocities,
        dtype=float
    )

    if wheel_velocities.shape != (NUM_WHEELS,):
        raise ValueError("Three wheel velocities are required.")

    if not np.all(np.isfinite(wheel_velocities)):
        raise ValueError("Invalid wheel velocities.")

    J = wheel_kinematic_matrix()

    # Returns [vx, vy, omega]
    return np.linalg.solve(
        J,
        wheel_velocities
    )


# Mobile base transformation matrix
def base_transformation(q_base):

    q_base = np.asarray(
        q_base,
        dtype=float
    )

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

#Mobile manipulator forward kinematics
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
        q_base,
        q_arm
    )

    return T[:3, 3]


# End-effector orientation relative to world frame
def mobile_end_effector_orientation(q_base, q_arm):

    T, _ = mobile_forward_kinematics(
        q_base,
        q_arm
    )

    return T[:3, :3]


# Grasp center transformation relative to world
def mobile_grasp_center_transformation(
    q_base,
    q_arm,
    width
):

    T_W0 = base_transformation(q_base)

    T_0c = grasp_center_transformation(
        q_arm,
        width
    )

    return T_W0 @ T_0c


# Grasp center position relative to world
def mobile_grasp_center_position(
    q_base,
    q_arm,
    width
):

    T = mobile_grasp_center_transformation(
        q_base,
        q_arm,
        width
    )

    return T[:3, 3]

#Forward kinematics tests for the robotic arm and mobile base
if __name__ == "__main__":

    np.set_printoptions(
        precision=6,
        suppress=True
    )
    
    
    #Test 1: Arm Forward Kinematics
    print("\nTEST 1: ARM FORWARD KINEMATICS")

    q = HOME.copy()

    T, positions = forward_kinematics(
        q,
        check_limits=True
    )

    expected_home = np.array([
        0.272,
        0.0,
        0.320
    ])

    print("\nJoint angles (degrees):")
    print(np.rad2deg(q))

    print("\nFinal transformation matrix:")
    print(T)

    print("\nEnd-effector position (m):")
    print(end_effector_position(q))

    print("\nExpected home position (m):")
    print(expected_home)

    print("\nFrame positions (m):")
    print(positions)

    assert np.allclose(
        T[:3, 3],
        expected_home
    )

    assert np.allclose(
        T[:3, :3],
        np.eye(3)
    )

    print("\nTEST 1 PASSED")


    #Test 2 Shoulder pan joint angle
    print("\nTEST 2: SHOULDER PAN")

    q_pan = HOME.copy()

    q_pan[0] = np.deg2rad(90)

    T_pan, _ = forward_kinematics(
        q_pan,
        check_limits=True
    )

    expected_pan = np.array([
        0.167,
        0.105,
        0.320
    ])

    print("\nShoulder pan position (m):")
    print(T_pan[:3, 3])

    print("\nExpected position (m):")
    print(expected_pan)

    assert np.allclose(
        T_pan[:3, 3],
        expected_pan
    )

    print("\nTEST 2 PASSED")

    #Test 3: Gripper rotation about local X-axis
    print("\nTEST 3: GRIPPER ROTATION")

    q_rotated = HOME.copy()

    q_rotated[4] = np.deg2rad(90)

    T_rotated, _ = forward_kinematics(
        q_rotated,
        check_limits=True
    )

    expected_rotation = np.array([
        [1, 0,  0],
        [0, 0, -1],
        [0, 1,  0]
    ])

    print("\nGripper rotation (degrees):")
    print(np.rad2deg(q_rotated[4]))

    print("\nGripper orientation:")
    print(T_rotated[:3, :3])

    print("\nGripper reference position (m):")
    print(T_rotated[:3, 3])

    # Wrist roll does not change the axial reference
    assert np.allclose(
        T_rotated[:3, 3],
        T[:3, 3]
    )

    assert np.allclose(
        T_rotated[:3, :3],
        expected_rotation
    )

    print("\nTEST 3 PASSED")

    #Test 4: Physical joint limits
    print("\nTEST 4: PHYSICAL JOINT LIMITS")

    print("\nLower limits (degrees):")
    print(np.rad2deg(LOWER_LIMITS))

    print("\nUpper limits (degrees):")
    print(np.rad2deg(UPPER_LIMITS))

    # Verify valid limit configurations
    forward_kinematics(
        LOWER_LIMITS,
        check_limits=True
    )

    forward_kinematics(
        UPPER_LIMITS,
        check_limits=True
    )

    # Verify invalid wrist rotation is rejected
    q_invalid = HOME.copy()

    q_invalid[4] = 2 * np.pi

    rejected = False

    try:

        forward_kinematics(
            q_invalid,
            check_limits=True
        )

    except ValueError:

        rejected = True

        print("\nInvalid 360-degree wrist rotation rejected.")

    assert rejected

    print("\nTEST 4 PASSED")

    #Test 5: Single moving finger grasp center position
    print("\nTEST 5: SINGLE MOVING FINGER")

    closed_center = grasp_center_position(
        HOME,
        GRIPPER_CLOSED_WIDTH
    )

    open_center = grasp_center_position(
        HOME,
        GRIPPER_OPEN_WIDTH
    )

    expected_closed = np.array([
        0.272,
        0.0,
        0.320
    ])

    expected_open = np.array([
        0.272,
        0.074,
        0.320
    ])

    print("\nClosed grasp center (m):")
    print(closed_center)

    print("\nOpen grasp center (m):")
    print(open_center)

    print("\nGrasp center displacement (m):")
    print(open_center - closed_center)

    assert np.allclose(
        closed_center,
        expected_closed
    )

    assert np.allclose(
        open_center,
        expected_open
    )

    # Verify that wrist roll rotates the grasp offset
    rotated_center = grasp_center_position(
        q_rotated,
        GRIPPER_OPEN_WIDTH
    )

    expected_rotated_center = np.array([
        0.272,
        0.0,
        0.394
    ])

    print("\nRotated open grasp center (m):")
    print(rotated_center)

    assert np.allclose(
        rotated_center,
        expected_rotated_center
    )

    print("\nTEST 5 PASSED")

    #Test 6: Wheel forward kinematics
    print("\nTEST 6: WHEEL FORWARD KINEMATICS")

    J = wheel_kinematic_matrix()

    expected_velocity = np.array([
        0.2,
        0.0,
        0.0
    ])

    wheel_velocities = J @ expected_velocity

    base_velocity = base_forward_kinematics(
        wheel_velocities
    )

    print("\nWheel kinematic matrix:")
    print(J)

    print("\nWheel velocities (rad/s):")
    print(wheel_velocities)

    print("\nBase velocity [vx, vy, omega]:")
    print(base_velocity)

    assert np.allclose(
        base_velocity,
        expected_velocity
    )

    # Verify independent lateral movement
    expected_lateral = np.array([
        0.0,
        0.2,
        0.0
    ])

    assert np.allclose(
        base_forward_kinematics(
            J @ expected_lateral
        ),
        expected_lateral
    )

    # Verify independent base rotation
    expected_angular = np.array([
        0.0,
        0.0,
        0.5
    ])

    assert np.allclose(
        base_forward_kinematics(
            J @ expected_angular
        ),
        expected_angular
    )

    print("\nTEST 6 PASSED")

  
    #Test 7: Mobile base transformation

    print("\nTEST 7: MOBILE BASE TRANSFORMATION")

    q_base = np.array([
        0.5,
        0.3,
        np.deg2rad(30)
    ])

    T_W0 = base_transformation(q_base)

    print("\nBase transformation matrix:")
    print(T_W0)

    assert np.allclose(
        T_W0[:3, 3],
        [0.5, 0.3, 0.0]
    )

    assert np.allclose(
        T_W0[:3, :3].T @ T_W0[:3, :3],
        np.eye(3)
    )

    print("\nTEST 7 PASSED")

    #Test 8 complete mobile manipulator forward kinematics

    print("\nTEST 8: COMPLETE MOBILE MANIPULATOR")

    T_Wg, world_positions = (
        mobile_forward_kinematics(
            q_base,
            HOME
        )
    )

    expected_world = np.array([
        0.5 + 0.272 * np.cos(np.deg2rad(30)),
        0.3 + 0.272 * np.sin(np.deg2rad(30)),
        0.320
    ])

    print("\nComplete transformation matrix:")
    print(T_Wg)

    print("\nGripper world position (m):")
    print(T_Wg[:3, 3])

    print("\nExpected world position (m):")
    print(expected_world)

    print("\nWorld frame positions (m):")
    print(world_positions)

    assert np.allclose(
        T_Wg,
        T_W0 @ T
    )

    assert np.allclose(
        T_Wg[:3, 3],
        expected_world
    )

    T_home, _ = mobile_forward_kinematics(
        BASE_HOME,
        HOME
    )

    assert np.allclose(
        T_home,
        T
    )

    print("\nTEST 8 PASSED")


    #Test 9: Base world velocity

    print("\nTEST 9: BASE WORLD VELOCITY")

    world_velocity = base_world_velocity(
        q_base,
        wheel_velocities
    )

    expected_world_velocity = np.array([
        0.2 * np.cos(np.deg2rad(30)),
        0.2 * np.sin(np.deg2rad(30)),
        0.0
    ])

    print("\nBase world velocity:")
    print(world_velocity)

    assert np.allclose(
        world_velocity,
        expected_world_velocity
    )

    print("\nTEST 9 PASSED")

    #Test 10 Mobile grasp center position

    print("\nTEST 10: MOBILE GRASP CENTER")

    world_grasp = mobile_grasp_center_position(
        q_base,
        HOME,
        GRIPPER_OPEN_WIDTH
    )

    expected_world_grasp = np.array([
        0.5
        + 0.272 * np.cos(np.deg2rad(30))
        - 0.074 * np.sin(np.deg2rad(30)),

        0.3
        + 0.272 * np.sin(np.deg2rad(30))
        + 0.074 * np.cos(np.deg2rad(30)),

        0.320
    ])

    print("\nMobile grasp center (m):")
    print(world_grasp)

    print("\nExpected mobile grasp center (m):")
    print(expected_world_grasp)

    assert np.allclose(
        world_grasp,
        expected_world_grasp
    )

    print("\nTEST 10 PASSED")

    print("\nALL 10 FORWARD KINEMATICS TESTS PASSED")
