import numpy as np
import matplotlib.pyplot as plt

from .robot_parameters import (
    GRIPPER_OPEN_WIDTH,
    GRIPPER_CLOSED_WIDTH,
    GRIPPER_MAX_DISPLACEMENT,
    GRIPPER_MAX_VELOCITY,
    GRIPPER_MAX_ACCELERATION
)

# Preserve existing parameter names for compatibility
OPEN_WIDTH = GRIPPER_OPEN_WIDTH
CLOSED_WIDTH = GRIPPER_CLOSED_WIDTH
MAX_DISPLACEMENT = GRIPPER_MAX_DISPLACEMENT
MAX_VELOCITY = GRIPPER_MAX_VELOCITY
MAX_ACCELERATION = GRIPPER_MAX_ACCELERATION

TOLERANCE = 1e-9


# Validate gripper parameters
def validate_gripper_parameters():

    parameters = [
        OPEN_WIDTH,
        CLOSED_WIDTH,
        MAX_DISPLACEMENT,
        MAX_VELOCITY,
        MAX_ACCELERATION
    ]

    if not np.all(np.isfinite(parameters)):
        raise ValueError("Invalid gripper parameters.")

    if CLOSED_WIDTH < 0 or OPEN_WIDTH <= CLOSED_WIDTH:
        raise ValueError("Invalid gripper width limits.")

    if MAX_VELOCITY <= 0 or MAX_ACCELERATION <= 0:
        raise ValueError("Motion limits must be positive.")

    expected_displacement = (
        OPEN_WIDTH - CLOSED_WIDTH
    ) / 2

    if not np.isclose(
        MAX_DISPLACEMENT,
        expected_displacement,
        atol=TOLERANCE,
        rtol=0
    ):
        raise ValueError("Inconsistent finger displacement.")


# Convert gripper width to finger displacement
def width_to_joint_position(width):

    validate_gripper_parameters()

    if not np.isfinite(width):
        raise ValueError("Gripper width must be finite.")

    if not (
        CLOSED_WIDTH - TOLERANCE
        <= width
        <= OPEN_WIDTH + TOLERANCE
    ):
        raise ValueError("Gripper width is outside its limits.")

    # Remove small numerical errors
    width = np.clip(
        width,
        CLOSED_WIDTH,
        OPEN_WIDTH
    )

    # Both fingers move symmetrically
    displacement = (
        width - CLOSED_WIDTH
    ) / 2

    return float(displacement)


# Convert finger displacement to gripper width
def joint_position_to_width(position):

    validate_gripper_parameters()

    if not np.isfinite(position):
        raise ValueError("Joint position must be finite.")

    if not (
        -TOLERANCE
        <= position
        <= MAX_DISPLACEMENT + TOLERANCE
    ):
        raise ValueError(
            "Finger displacement is outside its limits."
        )

    position = np.clip(
        position,
        0,
        MAX_DISPLACEMENT
    )

    # Calculate total opening width
    width = CLOSED_WIDTH + 2 * position

    return float(width)


# Calculate fully open finger position
def open_gripper():

    return width_to_joint_position(
        OPEN_WIDTH
    )


# Calculate fully closed finger position
def close_gripper():

    return width_to_joint_position(
        CLOSED_WIDTH
    )


# Calculate finger position for a requested grasp width
def grasp_object(object_width):

    return width_to_joint_position(
        object_width
    )


# Calculate minimum trajectory duration
def minimum_gripper_duration(
        start_position,
        end_position):

    validate_gripper_parameters()

    displacement = abs(
        end_position - start_position
    )

    # Maximum quintic velocity constraint
    velocity_duration = (
        1.875 * displacement
        / MAX_VELOCITY
    )

    # Maximum quintic acceleration constraint
    acceleration_duration = np.sqrt(
        (10 / np.sqrt(3))
        * displacement
        / MAX_ACCELERATION
    )

    return max(
        velocity_duration,
        acceleration_duration
    )


# Generate complete gripper trajectory
def generate_gripper_trajectory_full(
        start_width,
        end_width,
        duration=1.0,
        steps=30):

    validate_gripper_parameters()

    # Validate trajectory duration
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("Duration must be positive.")

    # Validate number of trajectory steps
    if not isinstance(steps, (int, np.integer)):
        raise ValueError("Steps must be an integer.")

    if steps < 2:
        raise ValueError("At least two steps are required.")

    # Convert widths to finger positions
    start = width_to_joint_position(
        start_width
    )

    end = width_to_joint_position(
        end_width
    )

    # Total finger displacement
    delta = end - start

    # Enforce velocity and acceleration limits
    required_duration = minimum_gripper_duration(
        start,
        end
    )

    duration = max(
        duration,
        required_duration
    )

    # Time vector
    time = np.linspace(
        0,
        duration,
        steps
    )

    # Normalized time
    tau = time / duration

    # Quintic position scaling
    s = (
        10 * tau**3
        - 15 * tau**4
        + 6 * tau**5
    )

    # Quintic velocity scaling
    s_dot = (
        30 * tau**2
        - 60 * tau**3
        + 30 * tau**4
    ) / duration

    # Quintic acceleration scaling
    s_ddot = (
        60 * tau
        - 180 * tau**2
        + 120 * tau**3
    ) / duration**2

    # Finger positions
    positions = start + s * delta

    # Finger velocities
    velocities = s_dot * delta

    # Finger accelerations
    accelerations = s_ddot * delta

    # Total gripper opening widths
    widths = CLOSED_WIDTH + 2 * positions

    # Total width velocities
    width_velocities = 2 * velocities

    # Total width accelerations
    width_accelerations = 2 * accelerations

    # Store complete trajectory
    trajectory = {
        "time": time,
        "positions": positions,
        "velocities": velocities,
        "accelerations": accelerations,
        "widths": widths,
        "width_velocities": width_velocities,
        "width_accelerations": width_accelerations
    }

    return trajectory


# Preserve original trajectory function
def generate_gripper_trajectory(
        start_width,
        end_width,
        duration=1.0,
        steps=30):

    trajectory = generate_gripper_trajectory_full(
        start_width,
        end_width,
        duration,
        steps
    )

    # Preserve original four return values
    return (
        trajectory["time"],
        trajectory["positions"],
        trajectory["velocities"],
        trajectory["widths"]
    )


# Generate trajectory for a requested grasp width
def generate_grasp_trajectory(
        current_width,
        object_width,
        duration=1.0,
        steps=50):

    # Validate requested grasp width
    grasp_object(object_width)

    return generate_gripper_trajectory_full(
        current_width,
        object_width,
        duration,
        steps
    )


# Verify gripper trajectory
def verify_gripper_trajectory(
        trajectory,
        start_width,
        end_width):

    tolerance = 1e-6

    positions = trajectory["positions"]
    velocities = trajectory["velocities"]
    accelerations = trajectory["accelerations"]
    widths = trajectory["widths"]

    # Verify finite trajectory values
    assert all(
        np.all(np.isfinite(values))
        for values in trajectory.values()
    )

    # Verify finger displacement limits
    assert np.all(
        positions >= -tolerance
    )

    assert np.all(
        positions <= MAX_DISPLACEMENT + tolerance
    )

    # Verify opening width limits
    assert np.all(
        widths >= CLOSED_WIDTH - tolerance
    )

    assert np.all(
        widths <= OPEN_WIDTH + tolerance
    )

    # Verify finger velocity limits
    assert np.max(
        np.abs(velocities)
    ) <= MAX_VELOCITY + tolerance

    # Verify finger acceleration limits
    assert np.max(
        np.abs(accelerations)
    ) <= MAX_ACCELERATION + tolerance

    # Verify initial and final widths
    assert np.isclose(
        widths[0],
        start_width,
        atol=tolerance
    )

    assert np.isclose(
        widths[-1],
        end_width,
        atol=tolerance
    )

    # Verify zero initial and final velocities
    assert np.isclose(
        velocities[0],
        0,
        atol=tolerance
    )

    assert np.isclose(
        velocities[-1],
        0,
        atol=tolerance
    )

    # Verify zero initial and final accelerations
    assert np.isclose(
        accelerations[0],
        0,
        atol=tolerance
    )

    assert np.isclose(
        accelerations[-1],
        0,
        atol=tolerance
    )

    # Verify symmetric finger displacement model
    assert np.allclose(
        widths,
        CLOSED_WIDTH + 2 * positions,
        atol=tolerance
    )

    return True


# Print trajectory results
def print_gripper_trajectory(trajectory):

    print("\nInitial width (m):")
    print(trajectory["widths"][0])

    print("\nFinal width (m):")
    print(trajectory["widths"][-1])

    print("\nInitial finger position (m):")
    print(trajectory["positions"][0])

    print("\nFinal finger position (m):")
    print(trajectory["positions"][-1])

    print("\nTrajectory duration (s):")
    print(trajectory["time"][-1])

    print("\nMaximum finger velocity (m/s):")
    print(np.max(
        np.abs(trajectory["velocities"])
    ))

    print("\nMaximum finger acceleration (m/s²):")
    print(np.max(
        np.abs(trajectory["accelerations"])
    ))

    print("\nInitial finger velocity:")
    print(trajectory["velocities"][0])

    print("\nFinal finger velocity:")
    print(trajectory["velocities"][-1])

    print("\nInitial finger acceleration:")
    print(trajectory["accelerations"][0])

    print("\nFinal finger acceleration:")
    print(trajectory["accelerations"][-1])


# Plot gripper trajectory
def plot_gripper_trajectory(
        trajectory,
        title="Gripper Trajectory"):

    time = trajectory["time"]

    # Plot total gripper opening width
    plt.figure(figsize=(9, 5))

    plt.plot(
        time,
        trajectory["widths"] * 1000
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Gripper Width (mm)")
    plt.title(title + " - Opening Width")
    plt.grid(True)
    plt.tight_layout()

    # Plot finger displacement
    plt.figure(figsize=(9, 5))

    plt.plot(
        time,
        trajectory["positions"] * 1000
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Finger Displacement (mm)")
    plt.title(title + " - Finger Position")
    plt.grid(True)
    plt.tight_layout()

    # Plot finger velocity
    plt.figure(figsize=(9, 5))

    plt.plot(
        time,
        trajectory["velocities"]
    )

    plt.axhline(
        MAX_VELOCITY,
        linestyle="--",
        label="Maximum Velocity"
    )

    plt.axhline(
        -MAX_VELOCITY,
        linestyle="--"
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Finger Velocity (m/s)")
    plt.title(title + " - Finger Velocity")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Plot finger acceleration
    plt.figure(figsize=(9, 5))

    plt.plot(
        time,
        trajectory["accelerations"]
    )

    plt.axhline(
        MAX_ACCELERATION,
        linestyle="--",
        label="Maximum Acceleration"
    )

    plt.axhline(
        -MAX_ACCELERATION,
        linestyle="--"
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Finger Acceleration (m/s²)")
    plt.title(title + " - Finger Acceleration")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()


# Test gripper control
if __name__ == "__main__":

    np.set_printoptions(
        precision=6,
        suppress=True
    )

    validate_gripper_parameters()

    # -----------------------------------------
    # TEST 1: GRIPPER LIMITS
    # -----------------------------------------

    print("\nTEST 1: GRIPPER LIMITS")

    print("\nMaximum opening width (m):")
    print(OPEN_WIDTH)

    print("\nMinimum closing width (m):")
    print(CLOSED_WIDTH)

    print("\nMaximum finger displacement (m):")
    print(MAX_DISPLACEMENT)

    print("\nFully open finger position:")
    print(open_gripper())

    print("\nFully closed finger position:")
    print(close_gripper())

    assert np.isclose(
        open_gripper(),
        MAX_DISPLACEMENT
    )

    assert np.isclose(
        close_gripper(),
        0
    )

    print("\nGripper limits test passed.")

    # -----------------------------------------
    # TEST 2: WIDTH CONVERSION
    # -----------------------------------------

    print("\nTEST 2: WIDTH CONVERSION")

    test_widths = np.linspace(
        CLOSED_WIDTH,
        OPEN_WIDTH,
        10
    )

    for width in test_widths:

        position = width_to_joint_position(
            width
        )

        recovered_width = joint_position_to_width(
            position
        )

        assert np.isclose(
            width,
            recovered_width
        )

    print("\nWidth conversion test passed.")

    # -----------------------------------------
    # TEST 3: CLOSING TRAJECTORY
    # -----------------------------------------

    print("\nTEST 3: CLOSING TRAJECTORY")

    closing = generate_gripper_trajectory_full(
        OPEN_WIDTH,
        CLOSED_WIDTH,
        duration=1.0,
        steps=150
    )

    print_gripper_trajectory(
        closing
    )

    verify_gripper_trajectory(
        closing,
        OPEN_WIDTH,
        CLOSED_WIDTH
    )

    # Verify closing direction
    assert np.all(
        np.diff(closing["widths"]) <= TOLERANCE
    )

    print("\nClosing trajectory test passed.")

    # -----------------------------------------
    # TEST 4: OPENING TRAJECTORY
    # -----------------------------------------

    print("\nTEST 4: OPENING TRAJECTORY")

    opening = generate_gripper_trajectory_full(
        CLOSED_WIDTH,
        OPEN_WIDTH,
        duration=1.0,
        steps=150
    )

    print_gripper_trajectory(
        opening
    )

    verify_gripper_trajectory(
        opening,
        CLOSED_WIDTH,
        OPEN_WIDTH
    )

    # Verify opening direction
    assert np.all(
        np.diff(opening["widths"]) >= -TOLERANCE
    )

    print("\nOpening trajectory test passed.")

    # -----------------------------------------
    # TEST 5: PARTIAL GRASP
    # -----------------------------------------

    print("\nTEST 5: PARTIAL GRASP")

    # Example object width of 50 mm
    object_width = 0.050

    grasp_position = grasp_object(
        object_width
    )

    print("\nRequested grasp width (m):")
    print(object_width)

    print("\nRequired finger displacement (m):")
    print(grasp_position)

    grasp = generate_grasp_trajectory(
        OPEN_WIDTH,
        object_width,
        duration=1.0,
        steps=150
    )

    print_gripper_trajectory(
        grasp
    )

    verify_gripper_trajectory(
        grasp,
        OPEN_WIDTH,
        object_width
    )

    print("\nPartial grasp test passed.")

    # -----------------------------------------
    # TEST 6: MOTION LIMIT ENFORCEMENT
    # -----------------------------------------

    print("\nTEST 6: MOTION LIMIT ENFORCEMENT")

    # Request an intentionally short duration
    requested_duration = 0.1

    limited = generate_gripper_trajectory_full(
        OPEN_WIDTH,
        CLOSED_WIDTH,
        duration=requested_duration,
        steps=150
    )

    print("\nRequested duration (s):")
    print(requested_duration)

    print("\nAdjusted duration (s):")
    print(limited["time"][-1])

    verify_gripper_trajectory(
        limited,
        OPEN_WIDTH,
        CLOSED_WIDTH
    )

    assert limited["time"][-1] > requested_duration

    print("\nMotion limit enforcement test passed.")

    # -----------------------------------------
    # TEST 7: INVALID WIDTH REJECTION
    # -----------------------------------------

    print("\nTEST 7: INVALID WIDTH REJECTION")

    invalid_widths = [
        CLOSED_WIDTH - 0.01,
        OPEN_WIDTH + 0.01,
        np.nan,
        np.inf
    ]

    for width in invalid_widths:

        try:

            width_to_joint_position(width)

        except ValueError:

            print("Rejected invalid width:", width)

        else:

            raise AssertionError(
                "Invalid width was accepted."
            )

    print("\nInvalid width rejection test passed.")

    # -----------------------------------------
    # TEST 8: BACKWARD COMPATIBILITY
    # -----------------------------------------

    print("\nTEST 8: BACKWARD COMPATIBILITY")

    time, positions, velocities, widths = (
        generate_gripper_trajectory(
            OPEN_WIDTH,
            CLOSED_WIDTH
        )
    )

    assert len(time) == 30
    assert len(positions) == 30
    assert len(velocities) == 30
    assert len(widths) == 30

    assert np.isclose(
        widths[0],
        OPEN_WIDTH
    )

    assert np.isclose(
        widths[-1],
        CLOSED_WIDTH
    )

    print("\nBackward compatibility test passed.")

    # -----------------------------------------
    # TEST 9: STATIONARY GRIPPER
    # -----------------------------------------

    print("\nTEST 9: STATIONARY GRIPPER")

    stationary = generate_gripper_trajectory_full(
        object_width,
        object_width,
        duration=1.0,
        steps=50
    )

    verify_gripper_trajectory(
        stationary,
        object_width,
        object_width
    )

    assert np.allclose(
        stationary["velocities"],
        0
    )

    assert np.allclose(
        stationary["accelerations"],
        0
    )

    print("\nStationary gripper test passed.")

    # -----------------------------------------
    # VISUALIZATION
    # -----------------------------------------

    plot_gripper_trajectory(
        closing,
        "Delilah Closing Claw"
    )

    plot_gripper_trajectory(
        opening,
        "Delilah Opening Claw"
    )

    plot_gripper_trajectory(
        grasp,
        "Delilah Partial Grasp"
    )

    print("\nAll gripper tests passed.")

    # Avoid GUI warning when using Agg
    if plt.get_backend().lower() == "agg":

        print("\nNon-GUI backend detected.")
        print("Numerical tests completed.")

        plt.close("all")

    else:

        plt.show()
