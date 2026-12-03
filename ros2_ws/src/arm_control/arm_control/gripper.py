
import numpy as np

# Gripper parameters in meters
# will need to change
OPEN_WIDTH = 0.080
CLOSED_WIDTH = 0.025
MAX_DISPLACEMENT = 0.0275
MAX_VELOCITY = 0.1


def width_to_joint_position(width):

    # Validate requested width
    if not np.isfinite(width):
        raise ValueError("Gripper width must be finite.")

    if not CLOSED_WIDTH <= width <= OPEN_WIDTH:
        raise ValueError("Gripper width is outside its limits.")

    # Convert width to finger displacement
    displacement = (width - CLOSED_WIDTH) / 2

    return displacement


def joint_position_to_width(position):

    # Validate finger displacement
    if not np.isfinite(position):
        raise ValueError("Joint position must be finite.")

    if not 0 <= position <= MAX_DISPLACEMENT:
        raise ValueError("Finger displacement is outside its limits.")

    # Convert finger displacement to width
    return CLOSED_WIDTH + 2 * position


def open_gripper():

    return width_to_joint_position(OPEN_WIDTH)


def close_gripper():

    return width_to_joint_position(CLOSED_WIDTH)


def generate_gripper_trajectory(
    start_width,
    end_width,
    duration=1.0,
    steps=30
):

    # Validate trajectory parameters
    if not np.isfinite(duration) or duration <= 0 or steps < 2:
        raise ValueError("Invalid trajectory parameters.")

    # Convert widths to joint positions
    start = width_to_joint_position(start_width)
    end = width_to_joint_position(end_width)

    # Enforce finger velocity limit
    minimum_duration = 1.5 * abs(end - start) / MAX_VELOCITY
    duration = max(duration, minimum_duration)

    # Time vector
    time = np.linspace(0, duration, steps)

    # Normalized time
    tau = time / duration

    # Cubic interpolation
    s = 3 * tau**2 - 2 * tau**3

    # Finger positions
    positions = start + s * (end - start)

    # Finger velocities
    velocities = (
        (6 * tau - 6 * tau**2)
        / duration
    ) * (end - start)

    # Gripper widths
    widths = CLOSED_WIDTH + 2 * positions

    return time, positions, velocities, widths


# Test gripper control
if __name__ == "__main__":

    print("Open gripper:")
    print(open_gripper(), "m")

    print("\nClosed gripper:")
    print(close_gripper(), "m")

    # Closing trajectory
    time, positions, velocities, widths = (
        generate_gripper_trajectory(
            OPEN_WIDTH,
            CLOSED_WIDTH
        )
    )

    print("\nClosing gripper:")
    print("Initial width:", widths[0], "m")
    print("Final width:", widths[-1], "m")
    print("Duration:", time[-1], "s")

    print("\nInitial joint position:")
    print(positions[0])

    print("\nFinal joint position:")
    print(positions[-1])

    print("\nMaximum finger velocity:")
    print(np.max(np.abs(velocities)), "m/s")

    # Opening trajectory
    time, positions, velocities, widths = (
        generate_gripper_trajectory(
            CLOSED_WIDTH,
            OPEN_WIDTH
        )
    )

    print("\nOpening gripper:")
    print("Initial width:", widths[0], "m")
    print("Final width:", widths[-1], "m")
    print("Duration:", time[-1], "s")

    print("\nGripper test completed.")
