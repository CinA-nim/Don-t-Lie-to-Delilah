
import numpy as np
import matplotlib.pyplot as plt

from arm_control.inverse_kinematics import inverse_kinematics
from arm_control.jacobian import end_effector_position

DOF = 5
HOME = np.zeros(DOF)

# Provisional maximum joint velocity (rad/s)
MAX_VELOCITY = 1.5


def generate_trajectory(q_start, q_end, duration=3.0, steps=100):

    q_start = np.asarray(q_start, dtype=float)
    q_end = np.asarray(q_end, dtype=float)

    # Validate joint configurations
    if q_start.shape != (DOF,) or q_end.shape != (DOF,):
        raise ValueError("Configurations must contain five joint angles.")

    if not np.all(np.isfinite(q_start)) or not np.all(np.isfinite(q_end)):
        raise ValueError("Joint angles must be finite.")

    if not np.isfinite(duration) or duration <= 0 or steps < 2:
        raise ValueError("Invalid duration or number of steps.")

    delta_q = q_end - q_start

    # Increase duration if required by velocity limit
    minimum_duration = 1.5 * np.max(np.abs(delta_q)) / MAX_VELOCITY
    duration = max(duration, minimum_duration)

    # Time vector
    time = np.linspace(0, duration, steps)

    # Normalized time
    tau = time / duration

    # Cubic scaling
    s = 3 * tau**2 - 2 * tau**3

    # Scaling velocity
    s_dot = (6 * tau - 6 * tau**2) / duration

    # Scaling acceleration
    s_ddot = (6 - 12 * tau) / duration**2

    # Joint positions
    positions = q_start + np.outer(s, delta_q)

    # Joint velocities
    velocities = np.outer(s_dot, delta_q)

    # Joint accelerations
    accelerations = np.outer(s_ddot, delta_q)

    return time, positions, velocities, accelerations


def calculate_cartesian_path(positions):

    # Convert joint configurations to Cartesian positions
    path = np.array([
        end_effector_position(q)
        for q in positions
    ])

    return path


# Test trajectory generation
if __name__ == "__main__":

    np.set_printoptions(precision=6, suppress=True)

    # Teddy bear position in meters
    target = np.array([0.30, -0.15, 0.15])

    # Calculate target joint configuration
    q_target, success, error = inverse_kinematics(
        target,
        HOME
    )

    if not success:
        print("Unable to reach target.")
        raise SystemExit(1)

    # Generate trajectory
    time, positions, velocities, accelerations = generate_trajectory(
        HOME,
        q_target,
        duration=3.0,
        steps=100
    )

    # Calculate end-effector path
    path = calculate_cartesian_path(positions)

    # Display trajectory results
    print("IK successful:", success)

    print("\nStarting joint angles (deg):")
    print(np.rad2deg(positions[0]))

    print("\nFinal joint angles (deg):")
    print(np.rad2deg(positions[-1]))

    print("\nStarting position (m):")
    print(path[0])

    print("\nFinal position (m):")
    print(path[-1])

    print("\nDesired position (m):")
    print(target)

    print("\nStarting joint velocities:")
    print(velocities[0])

    print("\nFinal joint velocities:")
    print(velocities[-1])

    print("\nTrajectory duration (s):")
    print(time[-1])

    print("\nMaximum joint velocity (rad/s):")
    print(np.max(np.abs(velocities)))

    print("\nTrajectory dimensions:")
    print(positions.shape)

    print("\nFinal position error (mm):")
    print(np.linalg.norm(target - path[-1]) * 1000)

    joint_names = [
        "Joint 2",
        "Joint 3",
        "Joint 4",
        "Joint 5",
        "Joint 6"
    ]

    # Plot joint positions
    plt.figure(figsize=(9, 5))

    for i in range(DOF):
        plt.plot(
            time,
            np.rad2deg(positions[:, i]),
            label=joint_names[i]
        )

    plt.xlabel("Time (s)")
    plt.ylabel("Joint Position (deg)")
    plt.title("Delilah Joint Position Trajectory")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Plot joint velocities
    plt.figure(figsize=(9, 5))

    for i in range(DOF):
        plt.plot(
            time,
            velocities[:, i],
            label=joint_names[i]
        )

    plt.xlabel("Time (s)")
    plt.ylabel("Joint Velocity (rad/s)")
    plt.title("Delilah Joint Velocity Trajectory")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Plot joint accelerations
    plt.figure(figsize=(9, 5))

    for i in range(DOF):
        plt.plot(
            time,
            accelerations[:, i],
            label=joint_names[i]
        )

    plt.xlabel("Time (s)")
    plt.ylabel("Joint Acceleration (rad/s²)")
    plt.title("Delilah Joint Acceleration Trajectory")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Plot Cartesian end-effector trajectory
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")

    ax.plot(
        path[:, 0],
        path[:, 1],
        path[:, 2],
        label="End-Effector Path"
    )

    ax.scatter(
        *path[0],
        color="green",
        s=80,
        label="Home"
    )

    ax.scatter(
        *target,
        color="red",
        s=80,
        label="Target"
    )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("Delilah Cartesian Trajectory")
    ax.legend()
    ax.set_box_aspect([1, 1, 1])

    plt.tight_layout()
    plt.show()
