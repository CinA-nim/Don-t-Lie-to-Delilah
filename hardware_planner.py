"""ROS-based hardware pickup planner."""

import argparse
import time
import numpy as np
import rclpy

from robot_control import RobotControl
from kinematics.inverse_kinematics import inverse_kinematics
from kinematics.forward_kinematics import (
    grasp_position,
    joint_positions,
    finger_direction
)


OBJECTS = {
    "tissue": {
        "name": "Tissues",
        "position": [0.30, 0.00, 0.07],
        "grasp": "side"
    },
    "flower": {
        "name": "Sunflower",
        "position": [0.30, 0.12, 0.08],
        "grasp": "side"
    },
    "toy": {
        "name": "Dinosaur",
        "position": [0.32, -0.08, 0.07],
        "grasp": "side"
    },
    "candy": {
        "name": "Reese's",
        "position": [0.25, -0.05, 0.01],
        "grasp": "top"
    }
}

DELIVERY_POSITIONS = [
    [0.25, -0.15, 0.07],
    [0.28, -0.10, 0.07],
    [0.30, -0.10, 0.07],
    [0.28, -0.05, 0.07]
]

APPROACH_HEIGHT = 0.05
SUPPORT_Z = -0.03495


def normalize(vector):
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def wait_for_feedback(robot, timeout=10.0):
    end = time.monotonic() + timeout

    while rclpy.ok() and time.monotonic() < end:
        try:
            return robot.feedback()
        except RuntimeError:
            robot.wait(0.2)

    raise RuntimeError("No robot feedback after 10 seconds")


def direction_candidates(position, grasp_type):
    x, y, _ = position
    angle = np.arctan2(y, x)

    directions = []

    if grasp_type == "top":
        directions.append(
            np.array([0.0, 0.0, -1.0])
        )

        for tilt in [10, 20]:
            a = np.radians(tilt)

            directions.append(normalize([
                np.sin(a) * np.cos(angle),
                np.sin(a) * np.sin(angle),
                -np.cos(a)
            ]))

    else:
        for yaw in [0, -10, 10, -20, 20]:
            for pitch in [0, -15, -30, 15, -45]:
                a = angle + np.radians(yaw)
                b = np.radians(pitch)

                directions.append(normalize([
                    np.cos(b) * np.cos(a),
                    np.cos(b) * np.sin(a),
                    np.sin(b)
                ]))

    return directions


def check_geometry(q):
    points = joint_positions(q)
    grasp = grasp_position(q)

    if not np.all(np.isfinite(points)):
        raise RuntimeError("Invalid geometry")

    if np.any(points[:, 2] < SUPPORT_Z + 0.02):
        raise RuntimeError("Insufficient table clearance")

    if grasp[2] < SUPPORT_Z + 0.02:
        raise RuntimeError("Grasp center too close to table")


def check_path(robot, start, target):
    distance = np.max(
        np.abs(np.degrees(target - start))
    )

    steps = max(
        2,
        int(np.ceil(distance / 0.5)) + 1
    )

    for q in np.linspace(start, target, steps):
        robot.validate(q)
        check_geometry(q)


def solve_position(robot, target, initial, direction):
    seeds = [
        initial,
        np.zeros(5),
        np.radians([0, 20, 20, 60, 0]),
        np.radians([0, 40, -40, 80, 90])
    ]

    candidates = []

    for seed in seeds:
        result = inverse_kinematics(
            target,
            q_initial=seed,
            direction=direction.copy(),
            tool="grasp",
            tolerance=0.003,
            attempts=3
        )

        if result is None or not result["success"]:
            continue

        q = np.asarray(result["q"])

        try:
            robot.validate(q)
            check_geometry(q)
            check_path(robot, initial, q)
        except RuntimeError:
            continue

        error = np.linalg.norm(
            grasp_position(q) - target
        )

        orientation_error = np.degrees(
            np.arccos(
                np.clip(
                    finger_direction(q) @ direction,
                    -1.0,
                    1.0
                )
            )
        )

        if error > 0.003:
            continue

        if orientation_error > 15.0:
            continue

        score = (
            np.linalg.norm(q - initial)
            + 10.0 * error
        )

        candidates.append((score, q.copy()))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0])

    return candidates[0][1]


def plan_segment(robot, start, positions, direction):
    planned = []
    q = start.copy()

    for name, position in positions:
        target = solve_position(
            robot,
            position,
            q,
            direction
        )

        if target is None:
            return None

        planned.append({
            "name": name,
            "position": position.copy(),
            "q": target.copy()
        })

        q = target

    return planned


def plan_pickup(robot, start, pickup, grasp_type):
    offset = np.array([
        0.0, 0.0, APPROACH_HEIGHT
    ])

    positions = [
        ("Approach object", pickup + offset),
        ("Reach object", pickup),
        ("Lift object", pickup + offset)
    ]

    directions = direction_candidates(
        pickup, grasp_type
    )

    for i, direction in enumerate(directions, 1):
        print(
            f"Pickup orientation "
            f"{i}/{len(directions)}: "
            f"{direction.round(3)}",
            flush=True
        )

        planned = plan_segment(
            robot,
            start,
            positions,
            direction
        )

        if planned is not None:
            return planned, direction

    raise RuntimeError(
        "No feasible pickup orientation found"
    )


def plan_delivery(robot, start, grasp_type,
                  delivery_override=None):

    offset = np.array([
        0.0, 0.0, APPROACH_HEIGHT
    ])

    locations = (
        [delivery_override]
        if delivery_override is not None
        else DELIVERY_POSITIONS
    )

    for location in locations:
        delivery = np.asarray(
            location, dtype=float
        )

        print(
            f"\nTrying delivery: {delivery}",
            flush=True
        )

        positions = [
            ("Approach delivery", delivery + offset),
            ("Lower object", delivery),
            ("Retract", delivery + offset)
        ]

        directions = direction_candidates(
            delivery, grasp_type
        )

        for direction in directions:
            planned = plan_segment(
                robot,
                start,
                positions,
                direction
            )

            if planned is not None:
                return planned, delivery, direction

    raise RuntimeError(
        "No feasible delivery trajectory found"
    )


def print_plan(planned):
    for waypoint in planned:
        q = waypoint["q"]

        print(f"\n{waypoint['name']}")
        print(
            "Target:",
            waypoint["position"].round(4)
        )
        print(
            "FK:",
            grasp_position(q).round(4)
        )
        print(
            "Joints:",
            np.degrees(q).round(2)
        )
        print(
            "Gripper direction:",
            finger_direction(q).round(3)
        )
        print("Preliminary geometry check: PASS")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--object",
        choices=OBJECTS.keys(),
        default="tissue"
    )

    parser.add_argument(
        "--pickup",
        nargs=3,
        type=float
    )

    parser.add_argument(
        "--delivery",
        nargs=3,
        type=float
    )

    args = parser.parse_args()

    obj = OBJECTS[args.object]

    pickup = np.array(
        args.pickup
        if args.pickup is not None
        else obj["position"],
        dtype=float
    )

    rclpy.init()
    robot = RobotControl()

    try:
        wait_for_feedback(robot)

        start = robot.joint_angles()

        print("\nDELILAH PICKUP PLANNER")
        print("Requested object:", obj["name"])
        print("Pickup:", pickup)
        print("Grasp type:", obj["grasp"])

        print(
            "Current grasp position:",
            grasp_position(start).round(4)
        )

        pickup_plan, pickup_direction = plan_pickup(
            robot,
            start,
            pickup,
            obj["grasp"]
        )

        delivery_plan, delivery, delivery_direction = (
            plan_delivery(
                robot,
                pickup_plan[-1]["q"],
                obj["grasp"],
                args.delivery
            )
        )

        planned = pickup_plan + delivery_plan

        print("\nSELECTED TRAJECTORY")
        print_plan(planned)

        print("\nPickup direction:", pickup_direction)
        print("Delivery direction:", delivery_direction)
        print("Selected delivery:", delivery)

        print("\nPlanning complete.")
        print("Waypoints:", len(planned))
        print("No physical movement commands sent.")

    except (RuntimeError, KeyboardInterrupt) as error:
        print("Stopped:", error)

    finally:
        robot.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
