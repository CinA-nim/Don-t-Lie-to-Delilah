import argparse
import numpy as np

from simulation.simulator import DelilahSimulator
from control.grasp_planner import GraspPlanner
from control.collision_checker import CollisionChecker
from control.motion_planner import MotionPlanner

from kinematics.forward_kinematics import grasp_position

from tests.test_physical_grasp import (
    find_plan,
    print_contacts
)


def report(robot, q_target, name, initial):

    q_actual = robot.joint_angles()

    target_tcp = grasp_position(q_target)
    actual_fk = grasp_position(q_actual)
    actual_tcp = robot.grasp_position()

    joint_error = np.degrees(
        q_actual - q_target
    )

    tracking_error = np.linalg.norm(
        target_tcp - actual_tcp
    )

    fk_error = np.linalg.norm(
        actual_fk - actual_tcp
    )

    motor_error = np.linalg.norm(
        target_tcp - actual_fk
    )

    object_position = robot.object_state(
        name
    )["position"]

    displacement = np.linalg.norm(
        object_position - initial
    )

    print("\nCommanded joints (deg):")
    print(np.degrees(q_target))

    print("Actual joints (deg):")
    print(np.degrees(q_actual))

    print("Joint errors (deg):")
    print(joint_error)

    print("Target TCP:")
    print(target_tcp)

    print("FK from actual joints:")
    print(actual_fk)

    print("MuJoCo TCP:")
    print(actual_tcp)

    print(
        "Total tracking error (mm):",
        tracking_error * 1000
    )

    print(
        "Motor-induced TCP error (mm):",
        motor_error * 1000
    )

    print(
        "FK calibration error (mm):",
        fk_error * 1000
    )

    print(
        "Object position:",
        object_position
    )

    print(
        "Object displacement (mm):",
        displacement * 1000
    )

    print_contacts(robot, name)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--view",
        action="store_true"
    )

    args = parser.parse_args()

    np.set_printoptions(
        precision=6,
        suppress=True
    )

    robot = DelilahSimulator(
        view=args.view,
        seed=42
    )

    try:

        name = "tissues"

        robot.set_gripper(100)
        robot.settle(1.0)

        initial = robot.object_state(
            name
        )["position"].copy()

        planner = GraspPlanner(robot)

        checker = CollisionChecker(
            support_z=planner.surface_z,
            robot=robot
        )

        motion = MotionPlanner(
            robot,
            checker
        )

        print("===== TRACKING DIAGNOSTIC =====")

        plan = find_plan(
            robot,
            planner,
            checker,
            motion,
            name
        )

        if plan is None:

            print("No valid plan found.")
            return

        candidate, home, approach = plan

        print("\n===== HOME =====")

        report(
            robot,
            robot.joint_angles(),
            name,
            initial
        )

        print("\n===== APPROACH =====")

        robot.execute_trajectory(
            home,
            gripper=100
        )

        for seconds in [1, 2, 3]:

            robot.settle(seconds)

            print(
                f"\nAdditional settling: {seconds}s"
            )

            report(
                robot,
                candidate["q_approach"],
                name,
                initial
            )

        print("\n===== GRASP MOVEMENT =====")

        for index, q in enumerate(
            approach["position"]
        ):

            robot.command(q, 100)

            robot.step(
                realtime=robot.view
            )

            checker.sync_state()

            collisions = checker.detect_collisions(
                target=name,
                allow_target_contact=False
            )

            if collisions:

                print(
                    "\nUnexpected contact at sample:",
                    index
                )

                print(collisions)

                robot.command(
                    robot.joint_angles(),
                    100
                )

                report(
                    robot,
                    q,
                    name,
                    initial
                )

                print(
                    "\nStopped due to contact."
                )

                return

        print("\n===== GRASP TRACKING =====")

        for seconds in [1, 2, 3]:

            robot.settle(seconds)

            print(
                f"\nAdditional settling: {seconds}s"
            )

            report(
                robot,
                candidate["q_grasp"],
                name,
                initial
            )

        print("\n===== DIAGNOSTIC COMPLETE =====")

    finally:

        if args.view:

            print("\nClose viewer to exit.")

            while robot.sim.viewer_is_open():

                robot.step(
                    realtime=True
                )

        robot.close()


if __name__ == "__main__":
    main()