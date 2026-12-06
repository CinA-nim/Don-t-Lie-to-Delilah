import numpy as np

# Arm dimensions measured in meters of robot arm
L0x = 0.105
L0z = 0.095

L1x = 0.062

L2x = 0.040
L2z = 0.085

L3x = 0.115

L4z = 0.140

L5x = 0.085

Lg = 0.095

# Fixed joint angles (rad)
THETA_0 = 0.0
THETA_1 = 0.0

# Active arm joints
DOF = 5

JOINT_NAMES = [
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6"
]

#Arm Joint Limits
# Measured minimum joint angles (rad)
LOWER_LIMITS = np.deg2rad([
    -110.0,
    -100.0,
    -96.8,
    -95.0,
    -157.2
])

# Measured maximum joint angles (rad)
UPPER_LIMITS = np.deg2rad([
    220.0,
    100.0,
    96.8,
    95.0,
    162.8
])

# Mathematical arm home configuration (rad)
HOME = np.zeros(DOF)

# Position tolerance (meters)
TOLERANCE = 0.001

#Omnidirectional mobile base parameters
NUM_WHEELS = 3

# Actual wheel dimensions (meters)
WHEEL_DIAMETER = 0.085
WHEEL_RADIUS = WHEEL_DIAMETER / 2
WHEEL_WIDTH = 0.045

# Distance from base center to each wheel center
BASE_RADIUS = 0.140

# Actual platform dimensions (meters)
PLATFORM_DIAMETER = 0.210
PLATFORM_RADIUS = PLATFORM_DIAMETER / 2

# Reported thickness and heights
# Thickness discrepancy still needs verification
PLATFORM_THICKNESS = 0.057
PLATFORM_BOTTOM_HEIGHT = 0.028
PLATFORM_TOP_HEIGHT = 0.080

# wWheel angular placement (rad)
# Verify actual wheel mounting directions?
WHEEL_ANGLES = np.deg2rad([
    0, 120, 240
])

# Base configuration [x, y, heading]
BASE_HOME = np.zeros(3)

# Complete mobile manipulator configuration
MOBILE_DOF = DOF + 3

MOBILE_HOME = np.concatenate([
    BASE_HOME,
    HOME
])

# Provisional simulation limits
# Must be verified before physical motor control?
#Trajectory Motion Limits

# Arm joint limits
MAX_VELOCITY = 1.5       # rad/s
MAX_ACCELERATION = 3.0   # rad/s^2

# Mobile base velocity limits
MAX_BASE_LINEAR_VELOCITY = 0.25    # m/s
MAX_BASE_ANGULAR_VELOCITY = 0.5    # rad/s

# Mobile base acceleration limits
MAX_BASE_LINEAR_ACCELERATION = 0.5    # m/s^2
MAX_BASE_ANGULAR_ACCELERATION = 1.0    # rad/s^2

# Omnidirectional wheel limits
MAX_WHEEL_VELOCITY = 10.0       # rad/s
MAX_WHEEL_ACCELERATION = 20.0   # rad/s^2

#Gripper Claw Parameters in meeters

# Actual measured gripper dimensions
GRIPPER_OPEN_WIDTH = 0.150
GRIPPER_CLOSED_WIDTH = 0.002

GRIPPER_FINGER_LENGTH = 0.060
GRIPPER_FINGER_THICKNESS = 0.020
GRIPPER_FINGER_HEIGHT = 0.064

# Actual mechanism:
# One stationary finger and one moving finger
GRIPPER_MOVING_FINGERS = 1

# Total change in gripper opening width (meters)
GRIPPER_WIDTH_RANGE = (
    GRIPPER_OPEN_WIDTH - GRIPPER_CLOSED_WIDTH
)

# Temporary compatibility with existing symmetric
# simulation code. Not physical finger displacement.
# Update when correcting gripper.py and the URDF.
GRIPPER_MAX_DISPLACEMENT = (
    GRIPPER_WIDTH_RANGE / 2
)

# Backward-compatible variable names
OPEN_WIDTH = GRIPPER_OPEN_WIDTH
CLOSED_WIDTH = GRIPPER_CLOSED_WIDTH

# Provisional simulated finger motion limits
GRIPPER_MAX_VELOCITY = 0.1       # m/s
GRIPPER_MAX_ACCELERATION = 0.2   # m/s^2

#Pick-and-place parameters are provisional and must be verified before physical operation.

# Provisional Cartesian waypoint clearances (m)
APPROACH_HEIGHT = 0.10
LIFT_HEIGHT = 0.15
DELIVERY_CLEARANCE = 0.15

# Minimum movement durations (s)
ARM_DURATION = 3.0
MOBILE_DURATION = 5.0
GRIPPER_DURATION = 1.0

# Provisional delivery position in world coordinates (m)
DELIVERY_POSITION = np.array([
    0.20, 0.25, 0.15
])

# Provisional mobile simulation workspace
BASE_LOWER_LIMITS = np.array([
    -1.0,
    -1.0,
    -np.pi
])

BASE_UPPER_LIMITS = np.array([
    1.0,
    1.0,
    np.pi
])

# Default gripper rotation (rad)
DEFAULT_GRIPPER_ROTATION = 0.0

# MuJoCo simulation parameters

SIM_DOF = 5

SIM_JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll"
]

SIM_JOINT_POINTS = np.array([
    [0.06715, 0.00000, 0.08445],
    [0.09775, -0.01830, 0.13665],
    [0.11583, -0.01680, 0.25123],
    [0.24876, -0.01530, 0.27995],
    [0.30778, 0.00480, 0.29577]
])

SIM_JOINT_AXES = np.array([
    [0.0, 0.0, -1.0],
    [0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
    [-0.96593, 0.0, -0.25882]
])

SIM_JOINT_AXES /= np.linalg.norm(
    SIM_JOINT_AXES, axis=1, keepdims=True
)

# Simulation home configuration

SIM_HOME = np.zeros(SIM_DOF)

SIM_HOME_FINGERTIP = np.array([
    0.41257, 0.00480, 0.31039
])

SIM_HOME_FINGER_DIRECTION = np.array([
    0.96593, 0.0, 0.25882
])

SIM_HOME_FINGER_DIRECTION /= np.linalg.norm(
    SIM_HOME_FINGER_DIRECTION
)

# Simulation joint limits

SIM_LOWER_LIMITS = np.deg2rad([
    -115.0,
    -100.0,
    -90.0,
    -100.0,
    -100.0
])

SIM_UPPER_LIMITS = np.deg2rad([
    115.0,
    90.0,
    95.0,
    100.0,
    160.0
])

# Simulation mobile base

SIM_NUM_WHEELS = 3
SIM_WHEEL_RADIUS = 0.0628
SIM_WHEEL_DIAMETER = 2 * SIM_WHEEL_RADIUS

SIM_BASE_HOME = np.zeros(3)

SIM_MOBILE_DOF = SIM_DOF + 3

SIM_MOBILE_HOME = np.concatenate([
    SIM_BASE_HOME,
    SIM_HOME
])

SIM_MAX_WHEEL_VELOCITY = (
    3000.0 * 2.0 * np.pi / 4096.0
)

SIM_MAX_ARM_VELOCITY = np.deg2rad(180.0)

SIM_CONTROL_DT = 0.02

# Simulation rotational gripper

SIM_GRIPPER_MOVING_FINGERS = 1

SIM_JAW_CLOSED_ANGLE = -0.174533
SIM_JAW_OPEN_ANGLE = 1.745329

SIM_JAW_ANGLE_RANGE = (
    SIM_JAW_OPEN_ANGLE - SIM_JAW_CLOSED_ANGLE
)

SIM_GRIPPER_CLOSED_PERCENT = 0.0
SIM_GRIPPER_OPEN_PERCENT = 100.0
SIM_GRIPPER_HOME_PERCENT = 50.0

SIM_GRIPPER_STIFFNESS = 20.0
SIM_GRIPPER_MAX_TORQUE = 0.5

# Sites in the fixed jaw frame

SIM_GRIPPER_SITE = np.array([
    0.008, 0.0, 0.090
])

SIM_FINGERTIP_SITE = np.array([
    -0.013, 0.0, 0.105
])

# Simulation ROS 2 topics

SIM_ARM_COMMAND_TOPIC = "/arm_commands"
SIM_ARM_STATE_TOPIC = "/arm_state"

SIM_BASE_COMMAND_TOPIC = "/base_commands"
SIM_BASE_POSE_TOPIC = "/base_pose"

SIM_FINGERTIP_TOPIC = "/true_fingertip"
SIM_FK_POSE_TOPIC = "/fk_pose"

SIM_CAMERA_TOPIC = "/camera/image"

SIM_BASE_FRAME = "base"
SIM_BASE_COMMAND_TIMEOUT = 0.5