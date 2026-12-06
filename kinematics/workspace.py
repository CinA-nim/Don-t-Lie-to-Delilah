import numpy as np

from .forward_kinematics import (
    JOINT_LIMITS,
    grasp_position
)

from .inverse_kinematics import inverse_kinematics


def sample_workspace(samples=5000, seed=42):
    rng = np.random.default_rng(seed)

    configurations = rng.uniform(
        JOINT_LIMITS[:, 0],
        JOINT_LIMITS[:, 1],
        size=(samples, 5)
    )

    points = np.array([
        grasp_position(q)
        for q in configurations
    ])

    return points


def workspace_bounds(samples=5000):
    points = sample_workspace(samples)

    return {
        "minimum": points.min(axis=0),
        "maximum": points.max(axis=0)
    }


def is_reachable(target, q_initial=None):
    result = inverse_kinematics(
        target,
        q_initial=q_initial
    )

    return result["success"]


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    points = sample_workspace(10000)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        s=1,
        alpha=0.3
    )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("Delilah Arm Workspace")
    ax.set_box_aspect([1, 1, 1])

    plt.show()