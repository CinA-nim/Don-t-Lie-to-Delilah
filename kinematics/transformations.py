import numpy as np

def skew(v):
    x, y, z = np.asarray(v, dtype=float)

    return np.array([
        [0, -z, y],
        [z, 0, -x],
        [-y, x, 0]
    ])


def rotation_matrix(axis, theta):
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)

    K = skew(axis)

    return (
        np.eye(3)
        + np.sin(theta) * K
        + (1 - np.cos(theta)) * (K @ K)
    )


def homogeneous_transform(R, p):
    T = np.eye(4)

    T[:3, :3] = R
    T[:3, 3] = p

    return T


def translation_matrix(p):
    return homogeneous_transform(np.eye(3), p)


def joint_transform(axis, point, theta):
    point = np.asarray(point, dtype=float)

    R = rotation_matrix(axis, theta)
    p = (np.eye(3) - R) @ point

    return homogeneous_transform(R, p)


def transform_point(T, point):
    point = np.append(point, 1.0)

    return (T @ point)[:3]


def inverse_transform(T):
    R = T[:3, :3]
    p = T[:3, 3]

    return homogeneous_transform(R.T, -R.T @ p)