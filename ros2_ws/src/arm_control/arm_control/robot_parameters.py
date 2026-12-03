
import numpy as np

#Need to measure actual join length and update the numbers.
# Link dimensions in meters
L0x = 0.05
L0z = 0.12
L1x = 0.08
L2x = 0.04
L2z = 0.12
L3x = 0.16
L4z = 0.20
L5x = 0.10
Lg = 0.08

# Number of active joints
DOF = 5

# Joint names
JOINT_NAMES = [
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6"
]

# Joint limits in radians
JOINT_MIN = np.deg2rad([-180, -120, -120, -120, -180])
JOINT_MAX = np.deg2rad([180, 120, 120, 120, 180])

# Initial joint configuration
HOME = np.zeros(DOF)

# Gripper dimensions in meters 
#NEED TO Measure actual gripper measurments
GRIPPER_OPEN_WIDTH = 0.08
GRIPPER_CLOSED_WIDTH = 0.025
FINGER_LENGTH = 0.04

# Simulation parameters
TIME_STEP = 0.03
TRAJECTORY_STEPS = 80
IK_TOLERANCE = 0.001

# Object delivery position
DELIVERY_POSITION = np.array([0.20, 0.25, 0.15])
