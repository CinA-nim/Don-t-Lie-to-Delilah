import numpy as np
import matplotlib.pyplot as plt

from .robot_parameters import *

from .inverse_kinematics import (
    inverse_kinematics,
    mobile_inverse_kinematics,
    base_world_inverse_kinematics
)

from .forward_kinematics import (
    end_effector_position,
    mobile_end_effector_position
)

from .jacobian import (
    mobile_end_effector_twist
)


# Validate configuration vector
def validate_configuration(q, size):

    q = np.asarray(q, dtype=float)

    if q.shape != (size,):
        raise ValueError(
            f"Configuration must contain {size} values."
        )

    if not np.all(np.isfinite(q)):
        raise ValueError("Configuration must be finite.")

    return q


# Validate trajectory parameters
def validate_trajectory_parameters(duration, steps):

    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("Duration must be positive.")

    if not isinstance(steps, (int, np.integer)):
        raise ValueError("Steps must be an integer.")

    if steps < 2:
        raise ValueError("At least two steps are required.")


# Validate arm joint limits
def validate_joint_limits(q):

    if np.any(q < LOWER_LIMITS - 1e-9):
        raise ValueError("Joint below minimum limit.")

    if np.any(q > UPPER_LIMITS + 1e-9):
        raise ValueError("Joint above maximum limit.")


# Calculate minimum trajectory duration
def minimum_duration(
        displacement,
        velocity_limit,
        acceleration_limit):

    displacement = np.abs(displacement)

    # Maximum quintic scaling velocity
    velocity_duration = (
        1.875 * displacement / velocity_limit
    )

    # Maximum quintic scaling acceleration
    acceleration_duration = np.sqrt(
        (10 / np.sqrt(3))
        * displacement
        / acceleration_limit
    )

    return max(
        np.max(velocity_duration),
        np.max(acceleration_duration)
    )


# Quintic time scaling
def quintic_scaling(time, duration):

    tau = time / duration

    # Position scaling
    s = (
        10 * tau**3
        - 15 * tau**4
        + 6 * tau**5
    )

    # Velocity scaling
    s_dot = (
        30 * tau**2
        - 60 * tau**3
        + 30 * tau**4
    ) / duration

    # Acceleration scaling
    s_ddot = (
        60 * tau
        - 180 * tau**2
        + 120 * tau**3
    ) / duration**2

    return s, s_dot, s_ddot


# General quintic trajectory
def interpolate_trajectory(
        q_start,
        q_end,
        duration,
        steps):

    delta_q = q_end - q_start

    time = np.linspace(
        0,
        duration,
        steps
    )

    s, s_dot, s_ddot = quintic_scaling(
        time,
        duration
    )

    # Configuration positions
    positions = q_start + np.outer(
        s,
        delta_q
    )

    # Configuration velocities
    velocities = np.outer(
        s_dot,
        delta_q
    )

    # Configuration accelerations
    accelerations = np.outer(
        s_ddot,
        delta_q
    )

    return (
        time,
        positions,
        velocities,
        accelerations
    )


# Generate five-joint arm trajectory
def generate_trajectory(
        q_start,
        q_end,
        duration=3.0,
        steps=100):

    q_start = validate_configuration(
        q_start,
        DOF
    )

    q_end = validate_configuration(
        q_end,
        DOF
    )

    validate_joint_limits(q_start)
    validate_joint_limits(q_end)

    validate_trajectory_parameters(
        duration,
        steps
    )

    delta_q = q_end - q_start

    # Minimum duration from arm limits
    required_duration = minimum_duration(
        delta_q,
        MAX_VELOCITY,
        MAX_ACCELERATION
    )

    duration = max(
        duration,
        required_duration
    )

    return interpolate_trajectory(
        q_start,
        q_end,
        duration,
        steps
    )


# Calculate required mobile base duration
def minimum_base_duration(
        q_start,
        q_end):

    delta_q = q_end - q_start

    # Total planar displacement
    linear_distance = np.linalg.norm(
        delta_q[:2]
    )

    # Angular displacement
    angular_distance = abs(delta_q[2])

    # Linear motion limits
    linear_duration = minimum_duration(
        linear_distance,
        MAX_BASE_LINEAR_VELOCITY,
        MAX_BASE_LINEAR_ACCELERATION
    )

    # Angular motion limits
    angular_duration = minimum_duration(
        angular_distance,
        MAX_BASE_ANGULAR_VELOCITY,
        MAX_BASE_ANGULAR_ACCELERATION
    )

    return max(
        linear_duration,
        angular_duration
    )


# Calculate wheel velocities along base trajectory
def calculate_wheel_velocities(
        base_positions,
        base_velocities):

    base_positions = np.asarray(
        base_positions,
        dtype=float
    )

    base_velocities = np.asarray(
        base_velocities,
        dtype=float
    )

    if base_positions.ndim != 2:
        raise ValueError("Invalid base positions.")

    if base_positions.shape[1] != 3:
        raise ValueError("Expected three base coordinates.")

    if base_positions.shape != base_velocities.shape:
        raise ValueError("Base trajectory shapes must match.")

    if not np.all(np.isfinite(base_positions)):
        raise ValueError("Invalid base positions.")

    if not np.all(np.isfinite(base_velocities)):
        raise ValueError("Invalid base velocities.")

    wheel_velocities = np.array([
        base_world_inverse_kinematics(
            q_base,
            q_base_dot
        )
        for q_base, q_base_dot in zip(
            base_positions,
            base_velocities
        )
    ])

    return wheel_velocities


# Calculate wheel accelerations analytically
def calculate_wheel_accelerations(
        base_positions,
        base_velocities,
        base_accelerations):

    base_positions = np.asarray(
        base_positions,
        dtype=float
    )

    base_velocities = np.asarray(
        base_velocities,
        dtype=float
    )

    base_accelerations = np.asarray(
        base_accelerations,
        dtype=float
    )

    if base_positions.ndim != 2:
        raise ValueError("Invalid base positions.")

    if base_positions.shape[1] != 3:
        raise ValueError("Expected three base coordinates.")

    if not (
        base_positions.shape
        == base_velocities.shape
        == base_accelerations.shape
    ):
        raise ValueError("Base trajectory shapes must match.")

    if not all(
        np.all(np.isfinite(array))
        for array in (
            base_positions,
            base_velocities,
            base_accelerations
        )
    ):
        raise ValueError("Invalid base trajectory.")

    wheel_accelerations = []

    for q, q_dot, q_ddot in zip(
            base_positions,
            base_velocities,
            base_accelerations):

        psi = q[2]
        omega = q_dot[2]

        c = np.cos(psi)
        s = np.sin(psi)

        # World-to-base rotation
        R_inverse = np.array([
            [c,  s],
            [-s, c]
        ])

        # Rotation derivative
        R_inverse_dot = omega * np.array([
            [-s,  c],
            [-c, -s]
        ])

        # Local base acceleration
        local_acceleration = (
            R_inverse @ q_ddot[:2]
            + R_inverse_dot @ q_dot[:2]
        )

        # Complete local acceleration
        local_acceleration = np.array([
            local_acceleration[0],
            local_acceleration[1],
            q_ddot[2]
        ])

        # Convert local acceleration to wheel acceleration
        from .forward_kinematics import wheel_kinematic_matrix

        J = wheel_kinematic_matrix()

        wheel_accelerations.append(
            J @ local_acceleration
        )

    return np.array(wheel_accelerations)


# Conservative wheel-based duration bound
def minimum_wheel_duration(
        q_start,
        q_end):

    delta = q_end - q_start

    distance = np.linalg.norm(
        delta[:2]
    )

    heading_change = abs(delta[2])

    # Maximum wheel velocity bound
    velocity_bound = (
        1.875
        * (distance + BASE_RADIUS * heading_change)
        / WHEEL_RADIUS
    )

    velocity_duration = (
        velocity_bound / MAX_WHEEL_VELOCITY
    )

    # Maximum wheel acceleration bound
    acceleration_bound = (
        (10 / np.sqrt(3))
        * (distance + BASE_RADIUS * heading_change)
        + 1.875**2 * distance * heading_change
    ) / WHEEL_RADIUS

    acceleration_duration = np.sqrt(
        acceleration_bound
        / MAX_WHEEL_ACCELERATION
    )

    return max(
        velocity_duration,
        acceleration_duration
    )


# Generate mobile base trajectory
def generate_base_trajectory(
        q_start,
        q_end,
        duration=3.0,
        steps=100):

    q_start = validate_configuration(
        q_start,
        3
    )

    q_end = validate_configuration(
        q_end,
        3
    )

    validate_trajectory_parameters(
        duration,
        steps
    )

    # Enforce base and wheel limits
    duration = max(
        duration,
        minimum_base_duration(
            q_start,
            q_end
        ),
        minimum_wheel_duration(
            q_start,
            q_end
        )
    )

    return interpolate_trajectory(
        q_start,
        q_end,
        duration,
        steps
    )


# Generate coordinated base and arm trajectory
def generate_mobile_trajectory(
        q_start,
        q_end,
        duration=5.0,
        steps=200):

    q_start = validate_configuration(
        q_start,
        MOBILE_DOF
    )

    q_end = validate_configuration(
        q_end,
        MOBILE_DOF
    )

    validate_trajectory_parameters(
        duration,
        steps
    )

    # Separate base and arm configurations
    base_start = q_start[:3]
    base_end = q_end[:3]

    arm_start = q_start[3:]
    arm_end = q_end[3:]

    validate_joint_limits(arm_start)
    validate_joint_limits(arm_end)

    # Required arm duration
    arm_duration = minimum_duration(
        arm_end - arm_start,
        MAX_VELOCITY,
        MAX_ACCELERATION
    )

    # Required base duration
    base_duration = minimum_base_duration(
        base_start,
        base_end
    )

    # Required wheel duration
    wheel_duration = minimum_wheel_duration(
        base_start,
        base_end
    )

    # Synchronize all robot movements
    duration = max(
        duration,
        arm_duration,
        base_duration,
        wheel_duration
    )

    # Generate complete trajectory
    time, positions, velocities, accelerations = (
        interpolate_trajectory(
            q_start,
            q_end,
            duration,
            steps
        )
    )

    # Extract base trajectory
    base_positions = positions[:, :3]
    base_velocities = velocities[:, :3]
    base_accelerations = accelerations[:, :3]

    # Extract arm trajectory
    arm_positions = positions[:, 3:]
    arm_velocities = velocities[:, 3:]
    arm_accelerations = accelerations[:, 3:]

    # Calculate individual wheel velocities
    wheel_velocities = calculate_wheel_velocities(
        base_positions,
        base_velocities
    )

    # Calculate individual wheel accelerations
    wheel_accelerations = (
        calculate_wheel_accelerations(
            base_positions,
            base_velocities,
            base_accelerations
        )
    )

    # Store complete mobile trajectory
    trajectory = {
        "time": time,

        "positions": positions,
        "velocities": velocities,
        "accelerations": accelerations,

        "base_positions": base_positions,
        "base_velocities": base_velocities,
        "base_accelerations": base_accelerations,

        "arm_positions": arm_positions,
        "arm_velocities": arm_velocities,
        "arm_accelerations": arm_accelerations,

        "wheel_velocities": wheel_velocities,
        "wheel_accelerations": wheel_accelerations
    }

    return trajectory


# Calculate arm Cartesian trajectory
def calculate_cartesian_path(positions):

    path = np.array([
        end_effector_position(q)
        for q in positions
    ])

    return path


# Calculate mobile Cartesian trajectory
def calculate_mobile_cartesian_path(positions):

    positions = np.asarray(
        positions,
        dtype=float
    )

    if positions.ndim != 2:
        raise ValueError("Invalid mobile trajectory.")

    if positions.shape[1] != MOBILE_DOF:
        raise ValueError("Expected eight configuration variables.")

    path = np.array([
        mobile_end_effector_position(
            q[:3],
            q[3:]
        )
        for q in positions
    ])

    return path


# Calculate linear and angular end-effector velocities
def calculate_mobile_twists(trajectory):

    twists = np.array([
        mobile_end_effector_twist(
            q[:3],
            q[3:],
            q_dot[:3],
            q_dot[3:]
        )
        for q, q_dot in zip(
            trajectory["positions"],
            trajectory["velocities"]
        )
    ])

    return twists


# Verify arm trajectory
def verify_arm_trajectory(
        positions,
        velocities,
        accelerations):

    tolerance = 1e-6

    # Verify joint limits
    assert np.all(
        positions >= LOWER_LIMITS - tolerance
    )

    assert np.all(
        positions <= UPPER_LIMITS + tolerance
    )

    # Verify joint velocity limits
    assert np.max(
        np.abs(velocities)
    ) <= MAX_VELOCITY + tolerance

    # Verify joint acceleration limits
    assert np.max(
        np.abs(accelerations)
    ) <= MAX_ACCELERATION + tolerance

    # Verify initial and final velocities
    assert np.allclose(
        velocities[0],
        0,
        atol=tolerance
    )

    assert np.allclose(
        velocities[-1],
        0,
        atol=tolerance
    )

    # Verify initial and final accelerations
    assert np.allclose(
        accelerations[0],
        0,
        atol=tolerance
    )

    assert np.allclose(
        accelerations[-1],
        0,
        atol=tolerance
    )


# Verify complete mobile trajectory
def verify_mobile_trajectory(trajectory):

    tolerance = 1e-6

    # Verify arm trajectory
    verify_arm_trajectory(
        trajectory["arm_positions"],
        trajectory["arm_velocities"],
        trajectory["arm_accelerations"]
    )

    # Base velocities
    base_velocities = trajectory[
        "base_velocities"
    ]

    base_accelerations = trajectory[
        "base_accelerations"
    ]

    # Planar velocity magnitude
    linear_speed = np.linalg.norm(
        base_velocities[:, :2],
        axis=1
    )

    # Planar acceleration magnitude
    linear_acceleration = np.linalg.norm(
        base_accelerations[:, :2],
        axis=1
    )

    # Verify base linear velocity
    assert np.max(
        linear_speed
    ) <= MAX_BASE_LINEAR_VELOCITY + tolerance

    # Verify base angular velocity
    assert np.max(
        np.abs(base_velocities[:, 2])
    ) <= MAX_BASE_ANGULAR_VELOCITY + tolerance

    # Verify base linear acceleration
    assert np.max(
        linear_acceleration
    ) <= MAX_BASE_LINEAR_ACCELERATION + tolerance

    # Verify base angular acceleration
    assert np.max(
        np.abs(base_accelerations[:, 2])
    ) <= MAX_BASE_ANGULAR_ACCELERATION + tolerance

    # Verify wheel velocity limits
    assert np.max(
        np.abs(trajectory["wheel_velocities"])
    ) <= MAX_WHEEL_VELOCITY + tolerance

    # Verify wheel acceleration limits
    assert np.max(
        np.abs(trajectory["wheel_accelerations"])
    ) <= MAX_WHEEL_ACCELERATION + tolerance

    # Verify zero endpoint velocities
    assert np.allclose(
        trajectory["velocities"][0],
        0,
        atol=tolerance
    )

    assert np.allclose(
        trajectory["velocities"][-1],
        0,
        atol=tolerance
    )

    # Verify zero endpoint accelerations
    assert np.allclose(
        trajectory["accelerations"][0],
        0,
        atol=tolerance
    )

    assert np.allclose(
        trajectory["accelerations"][-1],
        0,
        atol=tolerance
    )


# Plot multiple trajectory components
def plot_components(
        time,
        data,
        labels,
        ylabel,
        title):

    plt.figure(figsize=(9, 5))

    for i in range(data.shape[1]):

        plt.plot(
            time,
            data[:, i],
            label=labels[i]
        )

    plt.xlabel("Time (s)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()


# Plot arm trajectory
def plot_arm_trajectory(
        time,
        positions,
        velocities,
        accelerations,
        path,
        target):

    joint_names = [
        "Joint 2",
        "Joint 3",
        "Joint 4",
        "Joint 5",
        "Joint 6"
    ]

    # Arm joint positions
    plot_components(
        time,
        np.rad2deg(positions),
        joint_names,
        "Joint Position (deg)",
        "Delilah Arm Joint Positions"
    )

    # Arm joint velocities
    plot_components(
        time,
        velocities,
        joint_names,
        "Joint Velocity (rad/s)",
        "Delilah Arm Joint Velocities"
    )

    # Arm joint accelerations
    plot_components(
        time,
        accelerations,
        joint_names,
        "Joint Acceleration (rad/s²)",
        "Delilah Arm Joint Accelerations"
    )

    # Cartesian trajectory
    fig = plt.figure(figsize=(8, 7))

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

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
    ax.set_title("Delilah Arm Cartesian Trajectory")
    ax.legend()

    plt.tight_layout()


# Plot complete mobile trajectory
def plot_mobile_trajectory(
        trajectory,
        path,
        target,
        twists):

    time = trajectory["time"]

    joint_names = [
        "Joint 2",
        "Joint 3",
        "Joint 4",
        "Joint 5",
        "Joint 6"
    ]

    wheel_names = [
        "Wheel 1",
        "Wheel 2",
        "Wheel 3"
    ]

    # Arm joint positions
    plot_components(
        time,
        np.rad2deg(
            trajectory["arm_positions"]
        ),
        joint_names,
        "Joint Position (deg)",
        "Mobile Manipulator Arm Positions"
    )

    # Arm joint velocities
    plot_components(
        time,
        trajectory["arm_velocities"],
        joint_names,
        "Joint Velocity (rad/s)",
        "Mobile Manipulator Arm Velocities"
    )

    # Arm joint accelerations
    plot_components(
        time,
        trajectory["arm_accelerations"],
        joint_names,
        "Joint Acceleration (rad/s²)",
        "Mobile Manipulator Arm Accelerations"
    )

    # Wheel velocities
    plot_components(
        time,
        trajectory["wheel_velocities"],
        wheel_names,
        "Wheel Velocity (rad/s)",
        "Omnidirectional Wheel Velocities"
    )

    # Wheel accelerations
    plot_components(
        time,
        trajectory["wheel_accelerations"],
        wheel_names,
        "Wheel Acceleration (rad/s²)",
        "Omnidirectional Wheel Accelerations"
    )

    # Base positions
    plot_components(
        time,
        trajectory["base_positions"][:, :2],
        ["Base X", "Base Y"],
        "Position (m)",
        "Mobile Base Position"
    )

    # Base heading
    plot_components(
        time,
        np.rad2deg(
            trajectory["base_positions"][:, 2:3]
        ),
        ["Heading"],
        "Heading (deg)",
        "Mobile Base Heading"
    )

    # Base linear velocities
    plot_components(
        time,
        trajectory["base_velocities"][:, :2],
        ["Vx", "Vy"],
        "Velocity (m/s)",
        "Mobile Base Linear Velocities"
    )

    # Base angular velocity
    plot_components(
        time,
        trajectory["base_velocities"][:, 2:3],
        ["Omega"],
        "Angular Velocity (rad/s)",
        "Mobile Base Angular Velocity"
    )

    # End-effector linear velocity
    plot_components(
        time,
        twists[:, :3],
        ["Vx", "Vy", "Vz"],
        "Velocity (m/s)",
        "End-Effector Linear Velocity"
    )

    # End-effector angular velocity
    plot_components(
        time,
        twists[:, 3:],
        ["Wx", "Wy", "Wz"],
        "Angular Velocity (rad/s)",
        "End-Effector Angular Velocity"
    )

    # Mobile base path
    base_path = trajectory[
        "base_positions"
    ]

    plt.figure(figsize=(7, 7))

    plt.plot(
        base_path[:, 0],
        base_path[:, 1],
        label="Mobile Base Path"
    )

    plt.scatter(
        base_path[0, 0],
        base_path[0, 1],
        color="green",
        s=80,
        label="Start"
    )

    plt.scatter(
        base_path[-1, 0],
        base_path[-1, 1],
        color="red",
        s=80,
        label="Final Base Position"
    )

    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.title("Delilah Mobile Base Trajectory")
    plt.axis("equal")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Complete Cartesian trajectory
    fig = plt.figure(figsize=(9, 7))

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    # End-effector trajectory
    ax.plot(
        path[:, 0],
        path[:, 1],
        path[:, 2],
        label="End-Effector Path"
    )

    # Mobile base trajectory
    ax.plot(
        base_path[:, 0],
        base_path[:, 1],
        np.zeros(len(base_path)),
        linestyle="--",
        label="Mobile Base Path"
    )

    ax.scatter(
        *path[0],
        color="green",
        s=80,
        label="Starting Gripper Position"
    )

    ax.scatter(
        *target,
        color="red",
        s=80,
        label="Target"
    )

    ax.set_xlabel("World X (m)")
    ax.set_ylabel("World Y (m)")
    ax.set_zlabel("World Z (m)")

    ax.set_title(
        "Delilah Complete Mobile Manipulator Trajectory"
    )

    ax.legend()

    plt.tight_layout()


# Test trajectory generation
if __name__ == "__main__":

    np.set_printoptions(
        precision=6,
        suppress=True
    )

    # -----------------------------------------
    # TEST 1: ARM TRAJECTORY
    # -----------------------------------------

    print("\nTEST 1: ARM TRAJECTORY")

    # Generate a known reachable target
    q_test = np.deg2rad([
        30,
        20,
        -30,
        15,
        90
    ])

    target = end_effector_position(
        q_test
    )

    # Calculate target joint configuration
    q_target, success, error = (
        inverse_kinematics(
            target,
            HOME,
            gripper_rotation=np.deg2rad(90)
        )
    )

    if not success:
        raise RuntimeError(
            "Unable to reach arm target."
        )

    # Generate arm trajectory
    time, positions, velocities, accelerations = (
        generate_trajectory(
            HOME,
            q_target,
            duration=3.0,
            steps=150
        )
    )

    # Calculate Cartesian trajectory
    path = calculate_cartesian_path(
        positions
    )

    print("\nIK successful:")
    print(success)

    print("\nStarting joint angles (deg):")
    print(np.rad2deg(positions[0]))

    print("\nFinal joint angles (deg):")
    print(np.rad2deg(positions[-1]))

    print("\nStarting gripper position (m):")
    print(path[0])

    print("\nFinal gripper position (m):")
    print(path[-1])

    print("\nDesired position (m):")
    print(target)

    print("\nTrajectory duration (s):")
    print(time[-1])

    print("\nMaximum joint velocity (rad/s):")
    print(np.max(np.abs(velocities)))

    print("\nMaximum joint acceleration (rad/s²):")
    print(np.max(np.abs(accelerations)))

    print("\nTrajectory dimensions:")
    print(positions.shape)

    print("\nFinal position error (mm):")
    print(
        np.linalg.norm(target - path[-1])
        * 1000
    )

    # Verify trajectory
    verify_arm_trajectory(
        positions,
        velocities,
        accelerations
    )

    assert np.allclose(
        positions[0],
        HOME
    )

    assert np.allclose(
        positions[-1],
        q_target
    )

    assert np.linalg.norm(
        target - path[-1]
    ) <= TOLERANCE

    print("\nArm trajectory test passed.")

    plot_arm_trajectory(
        time,
        positions,
        velocities,
        accelerations,
        path,
        target
    )

    # -----------------------------------------
    # TEST 2: MOBILE BASE TRAJECTORY
    # -----------------------------------------

    print("\nTEST 2: MOBILE BASE TRAJECTORY")

    base_target = np.array([
        0.5,
        0.3,
        np.deg2rad(30)
    ])

    base_time, base_positions, base_velocities, base_accelerations = (
        generate_base_trajectory(
            BASE_HOME,
            base_target,
            duration=3.0,
            steps=200
        )
    )

    wheel_velocities = (
        calculate_wheel_velocities(
            base_positions,
            base_velocities
        )
    )

    wheel_accelerations = (
        calculate_wheel_accelerations(
            base_positions,
            base_velocities,
            base_accelerations
        )
    )

    print("\nStarting base configuration:")
    print(base_positions[0])

    print("\nFinal base configuration:")
    print(base_positions[-1])

    print("\nTrajectory duration (s):")
    print(base_time[-1])

    print("\nMaximum wheel velocity (rad/s):")
    print(np.max(np.abs(wheel_velocities)))

    print("\nMaximum wheel acceleration (rad/s²):")
    print(np.max(np.abs(wheel_accelerations)))

    assert np.allclose(
        base_positions[-1],
        base_target
    )

    assert np.max(
        np.abs(wheel_velocities)
    ) <= MAX_WHEEL_VELOCITY + 1e-6

    assert np.max(
        np.abs(wheel_accelerations)
    ) <= MAX_WHEEL_ACCELERATION + 1e-6

    print("\nMobile base trajectory test passed.")

    # -----------------------------------------
    # TEST 3: COMPLETE MOBILE TRAJECTORY
    # -----------------------------------------

    print("\nTEST 3: COMPLETE MOBILE TRAJECTORY")

    # Known reachable world-frame target
    world_target = (
        mobile_end_effector_position(
            base_target,
            q_test
        )
    )

    # Example simulation workspace
    base_bounds = (
        np.array([
            -1.0,
            -1.0,
            -np.pi
        ]),
        np.array([
            1.0,
            1.0,
            np.pi
        ])
    )

    # Calculate complete robot configuration
    q_mobile_target, success, error = (
        mobile_inverse_kinematics(
            world_target,
            q_initial=MOBILE_HOME,
            base_bounds=base_bounds,
            gripper_rotation=np.deg2rad(90)
        )
    )

    if not success:
        raise RuntimeError(
            "Unable to reach mobile target."
        )

    # Generate synchronized trajectory
    trajectory = generate_mobile_trajectory(
        MOBILE_HOME,
        q_mobile_target,
        duration=5.0,
        steps=200
    )

    # Calculate world-frame Cartesian trajectory
    mobile_path = (
        calculate_mobile_cartesian_path(
            trajectory["positions"]
        )
    )

    # Calculate end-effector twists
    twists = calculate_mobile_twists(
        trajectory
    )

    print("\nMobile IK successful:")
    print(success)

    print("\nFinal base position (m):")
    print(q_mobile_target[:2])

    print("\nFinal base heading (deg):")
    print(np.rad2deg(q_mobile_target[2]))

    print("\nFinal arm joint angles (deg):")
    print(np.rad2deg(q_mobile_target[3:]))

    print("\nStarting gripper position:")
    print(mobile_path[0])

    print("\nFinal gripper position:")
    print(mobile_path[-1])

    print("\nDesired world position:")
    print(world_target)

    print("\nTrajectory duration (s):")
    print(trajectory["time"][-1])

    print("\nComplete trajectory dimensions:")
    print(trajectory["positions"].shape)

    print("\nBase trajectory dimensions:")
    print(trajectory["base_positions"].shape)

    print("\nArm trajectory dimensions:")
    print(trajectory["arm_positions"].shape)

    print("\nWheel trajectory dimensions:")
    print(trajectory["wheel_velocities"].shape)

    print("\nMaximum arm velocity (rad/s):")
    print(np.max(
        np.abs(trajectory["arm_velocities"])
    ))

    print("\nMaximum arm acceleration (rad/s²):")
    print(np.max(
        np.abs(trajectory["arm_accelerations"])
    ))

    print("\nMaximum base linear velocity (m/s):")
    print(np.max(
        np.linalg.norm(
            trajectory["base_velocities"][:, :2],
            axis=1
        )
    ))

    print("\nMaximum wheel velocity (rad/s):")
    print(np.max(
        np.abs(trajectory["wheel_velocities"])
    ))

    print("\nMaximum wheel acceleration (rad/s²):")
    print(np.max(
        np.abs(trajectory["wheel_accelerations"])
    ))

    print("\nStarting end-effector twist:")
    print(twists[0])

    print("\nFinal end-effector twist:")
    print(twists[-1])

    print("\nFinal position error (mm):")
    print(
        np.linalg.norm(
            world_target - mobile_path[-1]
        ) * 1000
    )

    # Verify complete trajectory
    verify_mobile_trajectory(
        trajectory
    )

    assert np.allclose(
        trajectory["positions"][0],
        MOBILE_HOME
    )

    assert np.allclose(
        trajectory["positions"][-1],
        q_mobile_target
    )

    assert np.linalg.norm(
        world_target - mobile_path[-1]
    ) <= TOLERANCE

    assert np.allclose(
        twists[0],
        0,
        atol=1e-6
    )

    assert np.allclose(
        twists[-1],
        0,
        atol=1e-6
    )

    print("\nComplete mobile trajectory test passed.")

    plot_mobile_trajectory(
        trajectory,
        mobile_path,
        world_target,
        twists
    )

    # -----------------------------------------
    # TEST 4: GRIPPER ROTATION TRAJECTORY
    # -----------------------------------------

    print("\nTEST 4: GRIPPER ROTATION TRAJECTORY")

    q_start = HOME.copy()
    q_end = HOME.copy()

    # Rotate gripper by 180 degrees
    q_end[4] = np.pi

    grip_time, grip_positions, grip_velocities, grip_accelerations = (
        generate_trajectory(
            q_start,
            q_end,
            duration=3.0,
            steps=150
        )
    )

    grip_path = calculate_cartesian_path(
        grip_positions
    )

    print("\nStarting gripper angle (deg):")
    print(np.rad2deg(grip_positions[0, 4]))

    print("\nFinal gripper angle (deg):")
    print(np.rad2deg(grip_positions[-1, 4]))

    print("\nGripper trajectory duration (s):")
    print(grip_time[-1])

    print("\nMaximum gripper velocity (rad/s):")
    print(np.max(
        np.abs(grip_velocities[:, 4])
    ))

    # Gripper roll should not change grasp position
    assert np.allclose(
        grip_path,
        grip_path[0],
        atol=1e-6
    )

    verify_arm_trajectory(
        grip_positions,
        grip_velocities,
        grip_accelerations
    )

    print("\nGripper rotation trajectory test passed.")

    print("\nAll trajectory tests passed.")

    plt.show()
