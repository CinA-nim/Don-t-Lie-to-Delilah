
import numpy as np
from .robot_parameters import *


def forward_kinematics(q):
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
        [c2, -s2, 0, L2x*c2],
        [s2,  c2, 0, L2x*s2],
        [0,   0,  1, L2z],
        [0,   0,  0, 1]
    ])

    # Transformation from frame 3 to 4
    T34 = np.array([
        [c3,  0, s3, -L3x*c3],
        [0,   1, 0,   0],
        [-s3, 0, c3,  L3x*s3],
        [0,   0, 0,   1]
    ])

    # Transformation from frame 4 to 5
    T45 = np.array([
        [c4,  0, s4, L4z*s4],
        [0,   1, 0,  0],
        [-s4, 0, c4, L4z*c4],
        [0,   0, 0,  1]
    ])

    # Transformation from frame 5 to 6
    T56 = np.array([
        [c5,  0, s5,  L5x*c5],
        [0,   1, 0,   0],
        [-s5, 0, c5, -L5x*s5],
        [0,   0, 0,   1]
    ])

    # Transformation from frame 6 to gripper
    T6g = np.array([
        [1, 0,   0,  Lg],
        [0, c6, -s6, 0],
        [0, s6,  c6, 0],
        [0, 0,   0,  1]
    ])

    # Individual transformation matrices
    transforms = [T01, T12, T23, T34, T45, T56, T6g]

    T = np.eye(4)
    positions = [T[:3, 3].copy()]

    # Calculate cumulative transformations
    for Ti in transforms:
        T = T @ Ti
        positions.append(T[:3, 3].copy())

    return T, np.array(positions)


def end_effector_position(q):

    T, _ = forward_kinematics(q)

    return T[:3, 3]


# Test forward kinematics
if __name__ == "__main__":

    q = HOME.copy()

    T, positions = forward_kinematics(q)

    print("Joint angles (degrees):")
    print(np.rad2deg(q))

    print("\nFinal transformation matrix:")
    print(T)

    print("\nEnd-effector position (meters):")
    print(T[:3, 3])

    print("\nFrame positions:")
    print(positions)
