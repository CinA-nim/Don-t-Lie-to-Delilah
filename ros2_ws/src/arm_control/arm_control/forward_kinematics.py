import numpy as np
from .robot_parameters import *


# Physical arm forward kinematics
def forward_kinematics(q, check_limits=False):

    q = np.asarray(q, dtype=float)

    if q.shape != (DOF,):
        raise ValueError("Five joint angles are required.")

    if not np.all(np.isfinite(q)):
        raise ValueError("Invalid joint angles.")

    if check_limits:
        if np.any(q < LOWER_LIMITS - 1e-9):
            raise ValueError("Joint angle below lower limit.")

        if np.any(q > UPPER_LIMITS + 1e-9):
            raise ValueError("Joint angle above upper limit.")

    t2, t3, t4, t5, t6 = q

    c2, s2 = np.cos(t2), np.sin(t2)
    c3, s3 = np.cos(t3), np.sin(t3)
    c4, s4 = np.cos(t4), np.sin(t4)
    c5, s5 = np.cos(t5), np.sin(t5)
    c6, s6 = np.cos(t6), np.sin(t6)

    T01 = np.array([
        [1, 0, 0, L0x],
        [0, 1, 0, 0],
        [0, 0, 1, L0z],
        [0, 0, 0, 1]
    ])

    T12 = np.array([
        [1, 0, 0, L1x],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])

    T23 = np.array([
        [c2, -s2, 0, L2x * c2],
        [s2,  c2, 0, L2x * s2],
        [0,    0, 1, L2z],
        [0,    0, 0, 1]
    ])

    T34 = np.array([
        [c3,  0, s3, -L3x * c3],
        [0,   1, 0,   0],
        [-s3, 0, c3,  L3x * s3],
        [0,   0, 0,   1]
    ])

    T45 = np.array([
        [c4,  0, s4, L4z * s4],
        [0,   1, 0,  0],
        [-s4, 0, c4, L4z * c4],
        [0,   0, 0,  1]
    ])

    T56 = np.array([
        [c5,  0, s5,  L5x * c5],
        [0,   1, 0,   0],
        [-s5, 0, c5, -L5x * s5],
        [0,   0, 0,   1]
    ])

    T6g = np.array([
        [1, 0,   0,  Lg],
        [0, c6, -s6, 0],
        [0, s6,  c6, 0],
        [0, 0,   0,  1]
    ])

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

    for Ti in transforms:

        T = T @ Ti

        positions.append(T[:3, 3].copy())

    return T, np.array(positions)


def end_effector_position(q):

    T, _ = forward_kinematics(q)

    return T[:3, 3]


def end_effector_orientation(q):

    T, _ = forward_kinematics(q)

    return T[:3, :3]


# Physical gripper center approximation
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

    offset = (width - GRIPPER_CLOSED_WIDTH) / 2

    return np.array([
        0.0,
        offset,
        0.0
    ])


def grasp_center_transformation(q, width):

    T, _ = forward_kinematics(q)

    offset = gripper_center_offset(width)

    T_offset = np.eye(4)

    T_offset[:3, 3] = offset

    return T @ T_offset


def grasp_center_position(q, width):

    T = grasp_center_transformation(q, width)

    return T[:3, 3]


# Physical omnidirectional wheel kinematics
def wheel_kinematic_matrix():

    r = WHEEL_RADIUS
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

    J = (1 / r) * np.column_stack([
        -np.sin(angles),
         np.cos(angles),
         np.full(NUM_WHEELS, L)
    ])

    if np.linalg.matrix_rank(J) < 3:
        raise ValueError("Invalid wheel configuration.")

    return J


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

    return np.linalg.solve(
        J,
        wheel_velocities
    )


# Planar mobile base transformation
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

    T_W0 = np.array([
        [c, -s, 0, x_b],
        [s,  c, 0, y_b],
        [0,  0, 1, 0],
        [0,  0, 0, 1]
    ])

    return T_W0


def base_world_velocity(q_base, wheel_velocities):

    T_W0 = base_transformation(q_base)

    local_velocity = base_forward_kinematics(
        wheel_velocities
    )

    R = T_W0[:3, :3]

    return R @ local_velocity


# Physical mobile manipulator
def mobile_forward_kinematics(q_base, q_arm):

    T_W0 = base_transformation(q_base)

    T_0g, positions = forward_kinematics(q_arm)

    T_Wg = T_W0 @ T_0g

    positions_h = np.column_stack([
        positions,
        np.ones(len(positions))
    ])

    world_positions = (
        T_W0 @ positions_h.T
    ).T[:, :3]

    return T_Wg, world_positions


def mobile_end_effector_position(q_base, q_arm):

    T, _ = mobile_forward_kinematics(
        q_base,
        q_arm
    )

    return T[:3, 3]


def mobile_end_effector_orientation(q_base, q_arm):

    T, _ = mobile_forward_kinematics(
        q_base,
        q_arm
    )

    return T[:3, :3]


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


# MuJoCo forward kinematics
def skew_symmetric(v):

    x, y, z = v

    return np.array([
        [0, -z, y],
        [z, 0, -x],
        [-y, x, 0]
    ])


def rotation_matrix(axis, angle):

    axis = np.asarray(axis, dtype=float)

    axis = axis / np.linalg.norm(axis)

    K = skew_symmetric(axis)

    return (
        np.eye(3)
        + np.sin(angle) * K
        + (1 - np.cos(angle)) * (K @ K)
    )


def joint_transformation(point, axis, angle):

    R = rotation_matrix(axis, angle)

    T = np.eye(4)

    T[:3, :3] = R
    T[:3, 3] = point - R @ point

    return T


def sim_home_transformation():

    x_axis = SIM_HOME_FINGER_DIRECTION.copy()

    # Provisional lateral axis
    y_axis = np.array([0.0, 1.0, 0.0])

    z_axis = np.cross(x_axis, y_axis)

    z_axis /= np.linalg.norm(z_axis)

    y_axis = np.cross(z_axis, x_axis)

    M = np.eye(4)

    M[:3, :3] = np.column_stack([
        x_axis,
        y_axis,
        z_axis
    ])

    M[:3, 3] = SIM_HOME_FINGERTIP

    return M


def sim_forward_kinematics(q, check_limits=False):

    q = np.asarray(q, dtype=float)

    if q.shape != (SIM_DOF,):
        raise ValueError("Five joint angles are required.")

    if not np.all(np.isfinite(q)):
        raise ValueError("Invalid joint angles.")

    if check_limits:

        if np.any(q < SIM_LOWER_LIMITS - 1e-9):
            raise ValueError("Joint angle below simulation limit.")

        if np.any(q > SIM_UPPER_LIMITS + 1e-9):
            raise ValueError("Joint angle above simulation limit.")

    T = np.eye(4)

    positions = [np.zeros(3)]

    for i in range(SIM_DOF):

        point = SIM_JOINT_POINTS[i]

        axis = SIM_JOINT_AXES[i]

        joint_position = (
            T[:3, :3] @ point + T[:3, 3]
        )

        positions.append(joint_position)

        T = T @ joint_transformation(
            point,
            axis,
            q[i]
        )

    T = T @ sim_home_transformation()

    positions.append(T[:3, 3].copy())

    return T, np.array(positions)


def sim_end_effector_position(q):

    T, _ = sim_forward_kinematics(q)

    return T[:3, 3]


def sim_end_effector_orientation(q):

    T, _ = sim_forward_kinematics(q)

    return T[:3, :3]


def sim_finger_direction(q):

    R = sim_end_effector_orientation(q)

    return R[:, 0]


# MuJoCo planar mobile manipulator
def sim_mobile_forward_kinematics(q_base, q_arm):

    T_W0 = base_transformation(q_base)

    T_0g, positions = sim_forward_kinematics(q_arm)

    T_Wg = T_W0 @ T_0g

    positions_h = np.column_stack([
        positions,
        np.ones(len(positions))
    ])

    world_positions = (
        T_W0 @ positions_h.T
    ).T[:, :3]

    return T_Wg, world_positions


def sim_mobile_end_effector_position(q_base, q_arm):

    T, _ = sim_mobile_forward_kinematics(
        q_base,
        q_arm
    )

    return T[:3, 3]


def sim_mobile_end_effector_orientation(q_base, q_arm):

    T, _ = sim_mobile_forward_kinematics(
        q_base,
        q_arm
    )

    return T[:3, :3]


# MuJoCo feedback conversions
def sim_arm_state_to_radians(arm_state):

    arm_state = np.asarray(arm_state, dtype=float)

    if arm_state.shape != (6,):
        raise ValueError("Expected six arm state values.")

    if not np.all(np.isfinite(arm_state)):
        raise ValueError("Invalid arm state.")

    return np.deg2rad(arm_state[:5])


def sim_base_pose_to_radians(base_pose):

    base_pose = np.asarray(base_pose, dtype=float)

    if base_pose.shape != (3,):
        raise ValueError("Expected three base pose values.")

    if not np.all(np.isfinite(base_pose)):
        raise ValueError("Invalid base pose.")

    q_base = base_pose.copy()

    q_base[2] = np.deg2rad(q_base[2])

    return q_base


# Forward kinematics tests
if __name__ == "__main__":

    np.set_printoptions(
        precision=6,
        suppress=True
    )

    print("\nPHYSICAL ROBOT TESTS")

    print("\nTEST 1: ARM HOME")

    T, positions = forward_kinematics(
        HOME,
        check_limits=True
    )

    expected_home = np.array([
        0.272, 0.0, 0.320
    ])

    print("Transformation:\n", T)
    print("End-effector position:", T[:3, 3])
    print("Frame positions:\n", positions)

    assert np.allclose(
        T[:3, 3],
        expected_home
    )

    assert np.allclose(
        T[:3, :3],
        np.eye(3)
    )

    print("TEST 1 PASSED")


    print("\nTEST 2: SHOULDER PAN")

    q_pan = HOME.copy()
    q_pan[0] = np.deg2rad(90)

    T_pan, _ = forward_kinematics(
        q_pan,
        check_limits=True
    )

    expected_pan = np.array([
        0.167, 0.105, 0.320
    ])

    print("Position:", T_pan[:3, 3])

    assert np.allclose(
        T_pan[:3, 3],
        expected_pan
    )

    print("TEST 2 PASSED")


    print("\nTEST 3: WRIST ROLL")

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

    print("Orientation:\n", T_rotated[:3, :3])

    assert np.allclose(
        T_rotated[:3, 3],
        T[:3, 3]
    )

    assert np.allclose(
        T_rotated[:3, :3],
        expected_rotation
    )

    print("TEST 3 PASSED")


    print("\nTEST 4: PHYSICAL JOINT LIMITS")

    forward_kinematics(
        LOWER_LIMITS,
        check_limits=True
    )

    forward_kinematics(
        UPPER_LIMITS,
        check_limits=True
    )

    q_invalid = HOME.copy()
    q_invalid[4] = 2 * np.pi

    try:
        forward_kinematics(
            q_invalid,
            check_limits=True
        )

    except ValueError:
        print("Invalid joint angle rejected.")

    else:
        raise AssertionError("Joint limit validation failed.")

    print("TEST 4 PASSED")


    print("\nTEST 5: GRASP CENTER")

    closed_center = grasp_center_position(
        HOME,
        GRIPPER_CLOSED_WIDTH
    )

    open_center = grasp_center_position(
        HOME,
        GRIPPER_OPEN_WIDTH
    )

    rotated_center = grasp_center_position(
        q_rotated,
        GRIPPER_OPEN_WIDTH
    )

    print("Closed center:", closed_center)
    print("Open center:", open_center)
    print("Rotated center:", rotated_center)

    assert np.allclose(
        closed_center,
        [0.272, 0.0, 0.320]
    )

    assert np.allclose(
        open_center,
        [0.272, 0.074, 0.320]
    )

    assert np.allclose(
        rotated_center,
        [0.272, 0.0, 0.394]
    )

    print("TEST 5 PASSED")


    print("\nTEST 6: WHEEL KINEMATICS")

    J = wheel_kinematic_matrix()

    expected_velocity = np.array([
        0.2, 0.0, 0.0
    ])

    wheel_velocities = J @ expected_velocity

    base_velocity = base_forward_kinematics(
        wheel_velocities
    )

    print("Wheel matrix:\n", J)
    print("Wheel velocities:", wheel_velocities)
    print("Base velocity:", base_velocity)

    assert np.allclose(
        base_velocity,
        expected_velocity
    )

    expected_lateral = np.array([
        0.0, 0.2, 0.0
    ])

    assert np.allclose(
        base_forward_kinematics(
            J @ expected_lateral
        ),
        expected_lateral
    )

    expected_angular = np.array([
        0.0, 0.0, 0.5
    ])

    assert np.allclose(
        base_forward_kinematics(
            J @ expected_angular
        ),
        expected_angular
    )

    print("TEST 6 PASSED")


    print("\nTEST 7: BASE TRANSFORMATION")

    q_base = np.array([
        0.5,
        0.3,
        np.deg2rad(30)
    ])

    T_W0 = base_transformation(q_base)

    print("Base transformation:\n", T_W0)

    assert np.allclose(
        T_W0[:3, 3],
        [0.5, 0.3, 0.0]
    )

    assert np.allclose(
        T_W0[:3, :3].T @ T_W0[:3, :3],
        np.eye(3)
    )

    print("TEST 7 PASSED")


    print("\nTEST 8: MOBILE MANIPULATOR")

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

    print("World transformation:\n", T_Wg)
    print("World position:", T_Wg[:3, 3])
    print("World frame positions:\n", world_positions)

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

    print("TEST 8 PASSED")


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

    print("World velocity:", world_velocity)

    assert np.allclose(
        world_velocity,
        expected_world_velocity
    )

    print("TEST 9 PASSED")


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

    print("World grasp center:", world_grasp)

    assert np.allclose(
        world_grasp,
        expected_world_grasp
    )

    print("TEST 10 PASSED")

    print("\nALL 10 PHYSICAL FK TESTS PASSED")


    print("\nMUJOCO SIMULATION TESTS")

    print("\nTEST 11: SIMULATION HOME")

    T_sim, sim_positions = sim_forward_kinematics(
        SIM_HOME,
        check_limits=True
    )

    print("Transformation:\n", T_sim)
    print("Fingertip:", T_sim[:3, 3])
    print("Joint positions:\n", sim_positions)

    assert np.allclose(
        T_sim[:3, 3],
        SIM_HOME_FINGERTIP
    )

    assert np.allclose(
        T_sim[:3, 0],
        SIM_HOME_FINGER_DIRECTION
    )

    print("TEST 11 PASSED")


    print("\nTEST 12: SIMULATION SHOULDER PAN")

    q_sim_pan = np.deg2rad([
        90, 0, 0, 0, 0
    ])

    sim_pan = sim_end_effector_position(
        q_sim_pan
    )

    expected_sim_pan = np.array([
        0.07195,
        -0.34542,
        0.31039
    ])

    print("Calculated:", sim_pan)
    print("Expected:", expected_sim_pan)

    assert np.allclose(
        sim_pan,
        expected_sim_pan
    )

    print("TEST 12 PASSED")


    print("\nTEST 13: SIMULATION WRIST ROLL")

    q_sim_roll = np.deg2rad([
        0, 0, 0, 0, 90
    ])

    sim_roll = sim_end_effector_position(
        q_sim_roll
    )

    sim_direction = sim_finger_direction(
        q_sim_roll
    )

    print("Fingertip:", sim_roll)
    print("Finger direction:", sim_direction)

    assert np.allclose(
        sim_direction,
        SIM_HOME_FINGER_DIRECTION
    )

    print("TEST 13 PASSED")


    print("\nTEST 14: SIMULATION ROTATION MATRIX")

    q_sim = np.deg2rad([
        40, 20, -30, 50, 30
    ])

    R_sim = sim_end_effector_orientation(
        q_sim
    )

    print("Rotation matrix:\n", R_sim)

    assert np.allclose(
        R_sim.T @ R_sim,
        np.eye(3)
    )

    assert np.isclose(
        np.linalg.det(R_sim),
        1.0
    )

    print("TEST 14 PASSED")


    print("\nTEST 15: SIMULATION JOINT LIMITS")

    sim_forward_kinematics(
        SIM_LOWER_LIMITS,
        check_limits=True
    )

    sim_forward_kinematics(
        SIM_UPPER_LIMITS,
        check_limits=True
    )

    try:
        sim_forward_kinematics(
            np.deg2rad([180, 0, 0, 0, 0]),
            check_limits=True
        )

    except ValueError:
        print("Invalid simulation angle rejected.")

    else:
        raise AssertionError("Simulation limit validation failed.")

    print("TEST 15 PASSED")


    print("\nTEST 16: SIMULATION MOBILE FK")

    T_sim_mobile, _ = sim_mobile_forward_kinematics(
        q_base,
        SIM_HOME
    )

    expected_sim_mobile = (
        base_transformation(q_base)
        @ sim_home_transformation()
    )

    print("World fingertip:", T_sim_mobile[:3, 3])

    assert np.allclose(
        T_sim_mobile,
        expected_sim_mobile
    )

    print("TEST 16 PASSED")


    print("\nTEST 17: ARM STATE CONVERSION")

    arm_state = [
        90, 0, 0, 0, 0, 50
    ]

    q_converted = sim_arm_state_to_radians(
        arm_state
    )

    print("Joint angles:", q_converted)

    assert np.allclose(
        q_converted,
        [np.pi / 2, 0, 0, 0, 0]
    )

    print("TEST 17 PASSED")


    print("\nTEST 18: BASE POSE CONVERSION")

    base_pose = [
        0.5, 0.3, 90
    ]

    base_converted = sim_base_pose_to_radians(
        base_pose
    )

    print("Base pose:", base_converted)

    assert np.allclose(
        base_converted,
        [0.5, 0.3, np.pi / 2]
    )

    print("TEST 18 PASSED")

    print("\nALL 8 SIMULATION NUMERICAL TESTS PASSED")


    print("\nPREVIOUS MUJOCO FEEDBACK COMPARISON")

    arm_state = [
        -0.007427347269959526,
        1.2058361364009187,
        1.0528588933428011,
        0.27259146267526546,
        0.008785320390870766,
        49.98179781837041
    ]

    q_feedback = sim_arm_state_to_radians(
        arm_state
    )

    calculated = sim_end_effector_position(
        q_feedback
    )

    measured = np.array([
        0.4171864091259558,
        0.00484338008428968,
        0.29745369542057337
    ])

    error = np.linalg.norm(
        calculated - measured
    )

    print("Calculated fingertip:", calculated)
    print("Measured fingertip:", measured)
    print("Position error:", error, "m")
    print("Position error:", error * 1000, "mm")

    if error <= TOLERANCE:
        print("Previous feedback comparison passed.")

    else:
        print("Live feedback verification required.")

    print("\nALL 18 NUMERICAL FK TESTS PASSED")
    print("Live MuJoCo validation still pending.")