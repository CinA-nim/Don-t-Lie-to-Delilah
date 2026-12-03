import numpy as np

#Need to measure actual join length and update the numbers.
# Arm dimensions (meters)
L0x = 0.05
L0z = 0.12

L1x = 0.08

L2x = 0.04
L2z = 0.12

L3x = 0.16

L4z = 0.20

L5x = 0.10

Lg = 0.08

# Fixed joint angles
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

# Joint limits (radians)
LOWER_LIMITS = np.deg2rad([
    -180, -120, -120, -120, -180
])

UPPER_LIMITS = np.deg2rad([
    180, 120, 120, 120, 180
])

# Arm home configuration
HOME = np.zeros(DOF)

# Maximum joint velocity (rad/s)
MAX_VELOCITY = 1.5

# Position tolerance (meters)
TOLERANCE = 0.001

# Claw opening parameters (meters)
OPEN_WIDTH = 0.080
CLOSED_WIDTH = 0.025

# Omnidirectional mobile base
NUM_WHEELS = 3

# Wheel dimensions (meters)
WHEEL_RADIUS = 0.05
BASE_RADIUS = 0.15

# Wheel angular placement
WHEEL_ANGLES = np.deg2rad([
    0, 120, 240
])

# Base configuration [x, y, heading]
BASE_HOME = np.zeros(3)

# Complete mobile manipulator configuration
MOBILE_DOF = 8

MOBILE_HOME = np.concatenate([
    BASE_HOME,
    HOME
])
# ==========================================
# TRAJECTORY MOTION LIMITS
# ==========================================

# Arm joint limits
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