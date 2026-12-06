import numpy as np

from simulation.simulator import DelilahSimulator

from control.grasp_planner import GraspPlanner
from control.collision_checker import CollisionChecker
from control.motion_planner import MotionPlanner


def main():

    np.set_printoptions(
        precision=4,
        suppress=True
    )

    robot = DelilahSimulator(
        view=False,
        seed=42
    )

    try:

        robot.settle(1.0)

        grasp_planner = GraspPlanner(robot)

        checker = CollisionChecker(
            support_z=grasp_planner.surface_z,
            robot=robot
        )

        motion_planner = MotionPlanner(
            robot,
            checker
        )

        q_home = robot.joint_angles()

        passed = 0

        for name, config in robot.objects.items():

            print(
                f"\n===== {name.upper()} =====",
                flush=True
            )

            candidates = (
                grasp_planner.generate_candidates(
                    name, config
                )
            )

            print(
                "Kinematic candidates:",
                len(candidates)
            )

            counts = {
                "home_failed": 0,
                "approach_failed": 0,
                "closing_failed": 0,
                "passed": 0
            }

            selected = None

            for index, candidate in enumerate(
                candidates, 1
            ):

                q_approach = candidate[
                    "q_approach"
                ]

                q_grasp = candidate[
                    "q_grasp"
                ]

                print(
                    f"Testing candidate "
                    f"{index}/{len(candidates)}",
                    flush=True
                )

                if not checker.configuration_safe(
                    q_approach,
                    gripper=100.0,
                    target=name
                ):

                    counts["home_failed"] += 1
                    continue

                if not checker.configuration_safe(
                    q_grasp,
                    gripper=100.0,
                    target=name
                ):

                    counts["approach_failed"] += 1
                    continue

                approach_path = (
                    motion_planner.plan_cartesian_path(
                        q_approach,
                        q_grasp,
                        gripper=100.0,
                        target=name
                    )
                )

                approach_method = "Cartesian"

                if approach_path is None:

                    direct = (
                        motion_planner.joint_trajectory(
                            q_approach,
                            q_grasp
                        )
                    )

                    if motion_planner.validate(
                        direct,
                        gripper=100.0,
                        target=name
                    ):

                        approach_path = direct
                        approach_method = "Joint space"

                if approach_path is None:

                    counts["approach_failed"] += 1
                    continue

                if not checker.gripper_motion_safe(
                    q_grasp,
                    start_percent=100.0,
                    end_percent=0.0,
                    target=name
                ):

                    counts["closing_failed"] += 1
                    continue

                home_path = (
                    motion_planner.plan_joint_path(
                        q_home,
                        q_approach,
                        gripper=100.0,
                        target=name,
                        attempts=150
                    )
                )

                if home_path is None:

                    counts["home_failed"] += 1
                    continue

                counts["passed"] += 1

                selected = {
                    "candidate": candidate,
                    "home_path": home_path,
                    "approach_path": approach_path,
                    "approach_method": approach_method
                }

                break

            print("\n===== COUNTS =====")

            for key, value in counts.items():

                print(f"{key}: {value}")

            if selected is None:

                print("Result: FAILED")

                print(
                    "Last collision:",
                    checker.last_collision
                )

                continue

            best = selected["candidate"]

            print("Result: PASSED")

            print("Pitch:", best["pitch"])

            print(
                "Yaw offset:",
                best["yaw_offset"]
            )

            print(
                "Approach method:",
                selected["approach_method"]
            )

            print(
                "Home path duration:",
                selected["home_path"]["duration"]
            )

            print(
                "Approach path duration:",
                selected["approach_path"]["duration"]
            )

            print(
                "Approach joints (deg):",
                np.degrees(
                    best["q_approach"]
                )
            )

            print(
                "Grasp joints (deg):",
                np.degrees(
                    best["q_grasp"]
                )
            )

            print(
                "Lift joints (deg):",
                np.degrees(
                    best["q_lift"]
                )
            )

            passed += 1

        print("\n===== FINAL RESULTS =====")

        print(
            f"Objects passing motion planning: "
            f"{passed}/{len(robot.objects)}"
        )

    finally:
        robot.close()


if __name__ == "__main__":
    main()