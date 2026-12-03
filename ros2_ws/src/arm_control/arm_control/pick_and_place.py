import numpy as np

from arm_control.inverse_kinematics import inverse_kinematics
from arm_control.jacobian import end_effector_position
from arm_control.trajectory import generate_trajectory
from arm_control.gripper import (
    generate_gripper_trajectory,
    OPEN_WIDTH,
    CLOSED_WIDTH
)

# Robot configuration
HOME = np.zeros(5)

LOWER_LIMITS = np.deg2rad([-180, -120, -120, -120, -180])
UPPER_LIMITS = np.deg2rad([180, 120, 120, 120, 180])

# Pick-and-place parameters
APPROACH_HEIGHT = 0.10
LIFT_HEIGHT = 0.15
DELIVERY_CLEARANCE = 0.15

ARM_DURATION = 3.0
GRIPPER_DURATION = 1.0

# Default delivery position
DELIVERY_POSITION = np.array([0.20, 0.25, 0.15])


def calculate_waypoints(object_position, delivery_position):

    object_position = np.asarray(object_position, dtype=float)
    delivery_position = np.asarray(delivery_position, dtype=float)

    # Validate coordinates
    if object_position.shape != (3,):
        raise ValueError("Object position must contain x, y, z.")

    if delivery_position.shape != (3,):
        raise ValueError("Delivery position must contain x, y, z.")

    if not np.all(np.isfinite(object_position)):
        raise ValueError("Invalid object coordinates.")

    if not np.all(np.isfinite(delivery_position)):
        raise ValueError("Invalid delivery coordinates.")

    # Calculate intermediate positions
    approach = object_position + np.array([
        0, 0, APPROACH_HEIGHT
    ])

    lift = object_position + np.array([
        0, 0, LIFT_HEIGHT
    ])

    transport = delivery_position + np.array([
        0, 0, DELIVERY_CLEARANCE
    ])

    return {
        "approach": approach,
        "grasp": object_position,
        "lift": lift,
        "transport": transport,
        "delivery": delivery_position,
        "retreat": transport.copy()
    }


def plan_arm_motion(stage, q_start, target):

    # Calculate target joint angles
    q_end, success, error = inverse_kinematics(
        target,
        q_start
    )

    if not success:
        raise RuntimeError(
            f"IK failed during {stage}. "
            f"Position error: {error * 1000:.6f} mm"
        )

    # Generate smooth joint trajectory
    time, positions, velocities, accelerations = (
        generate_trajectory(
            q_start,
            q_end,
            duration=ARM_DURATION,
            steps=150
        )
    )

    # Store movement information
    return {
        "stage": stage,
        "type": "arm",
        "time": time,
        "positions": positions,
        "velocities": velocities,
        "accelerations": accelerations,
        "target": target.copy(),
        "final_q": q_end.copy(),
        "error": error
    }


def plan_gripper_motion(stage, start_width, end_width):

    # Generate gripper trajectory
    time, positions, velocities, widths = (
        generate_gripper_trajectory(
            start_width,
            end_width,
            duration=GRIPPER_DURATION,
            steps=50
        )
    )

    return {
        "stage": stage,
        "type": "gripper",
        "time": time,
        "positions": positions,
        "velocities": velocities,
        "widths": widths,
        "final_width": float(widths[-1])
    }


def plan_pick_and_place(
    object_position,
    delivery_position=DELIVERY_POSITION,
    q_initial=None,
    initial_width=OPEN_WIDTH
):

    # Set initial configuration
    if q_initial is None:
        q_initial = HOME.copy()

    current_q = np.asarray(q_initial, dtype=float).copy()
    current_width = float(initial_width)

    # Validate initial joint configuration
    if current_q.shape != (5,):
        raise ValueError("Five joint angles are required.")

    if not np.all(np.isfinite(current_q)):
        raise ValueError("Invalid initial joint angles.")

    if np.any(current_q < LOWER_LIMITS):
        raise ValueError("Initial joint angle below limit.")

    if np.any(current_q > UPPER_LIMITS):
        raise ValueError("Initial joint angle above limit.")

    # Calculate Cartesian waypoints
    waypoints = calculate_waypoints(
        object_position,
        delivery_position
    )

    sequence = []

    # Complete pick-and-place sequence
    stages = [
        ("Open gripper", "gripper", OPEN_WIDTH),
        ("Approach object", "arm", waypoints["approach"]),
        ("Move to grasp", "arm", waypoints["grasp"]),
        ("Close gripper", "gripper", CLOSED_WIDTH),
        ("Lift object", "arm", waypoints["lift"]),
        ("Transport object", "arm", waypoints["transport"]),
        ("Lower object", "arm", waypoints["delivery"]),
        ("Release object", "gripper", OPEN_WIDTH),
        ("Retreat", "arm", waypoints["retreat"])
    ]

    # Plan every stage before executing movement
    for stage, motion_type, target in stages:

        if motion_type == "arm":

            motion = plan_arm_motion(
                stage,
                current_q,
                target
            )

            current_q = motion["final_q"].copy()

        else:

            motion = plan_gripper_motion(
                stage,
                current_width,
                target
            )

            current_width = motion["final_width"]

        sequence.append(motion)

    # Return to home configuration
    time, positions, velocities, accelerations = (
        generate_trajectory(
            current_q,
            HOME,
            duration=ARM_DURATION,
            steps=150
        )
    )

    sequence.append({
        "stage": "Return home",
        "type": "arm",
        "time": time,
        "positions": positions,
        "velocities": velocities,
        "accelerations": accelerations,
        "target": end_effector_position(HOME),
        "final_q": HOME.copy(),
        "error": 0.0
    })

    return sequence


def print_sequence(sequence):

    total_duration = 0.0

    print("\nPICK-AND-PLACE SEQUENCE")
    print("=" * 50)

    for i, motion in enumerate(sequence, start=1):

        duration = motion["time"][-1]
        total_duration += duration

        print(f"\nStep {i}: {motion['stage']}")
        print(f"Motion type: {motion['type']}")
        print(f"Duration: {duration:.3f} s")

        if motion["type"] == "arm":

            print("Target position (m):")
            print(motion["target"])

            print("Final joint angles (deg):")
            print(np.rad2deg(motion["final_q"]))

            print("Achieved position (m):")
            print(
                end_effector_position(motion["final_q"])
            )

            print(
                f"Position error: "
                f"{motion['error'] * 1000:.6f} mm"
            )

            print(
                f"Maximum joint velocity: "
                f"{np.max(np.abs(motion['velocities'])):.6f} rad/s"
            )

        else:

            print(
                f"Final gripper width: "
                f"{motion['final_width']:.4f} m"
            )

    print("\n" + "=" * 50)
    print(f"Total stages: {len(sequence)}")
    print(f"Total planned duration: {total_duration:.3f} s")
    print("Pick-and-place planning successful.")


# Test autonomous planning
if __name__ == "__main__":

    np.set_printoptions(precision=6, suppress=True)

    # Example object coordinates
    objects = {
        "Teddy Bear": np.array([0.30, -0.15, 0.15]),
        "Smiley Toy": np.array([0.35, 0.00, 0.15]),
        "Stress Ball": np.array([0.30, 0.15, 0.15])
    }

    # Test each object independently
    for name, position in objects.items():

        print("\n" + "=" * 50)
        print(f"OBJECT: {name}")
        print(f"Object position: {position}")
        print(f"Delivery position: {DELIVERY_POSITION}")

        try:

            sequence = plan_pick_and_place(
                position,
                DELIVERY_POSITION
            )

            print_sequence(sequence)

        except (ValueError, RuntimeError) as error:

            print(f"Planning failed: {error}")

    # Test rejection of unreachable object
    print("\n" + "=" * 50)
    print("TEST: Unreachable object")

    try:

        plan_pick_and_place([2.0, 2.0, 2.0])

        print("Unexpected result: target accepted.")

    except (ValueError, RuntimeError) as error:

        print(f"Target correctly rejected: {error}")
