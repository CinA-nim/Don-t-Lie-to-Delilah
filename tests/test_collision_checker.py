import numpy as np

from simulation.simulator import DelilahSimulator
from control.grasp_planner import GraspPlanner
from control.collision_checker import CollisionChecker
from control.trajectory import generate_trajectory


def print_collision(checker):

    collision = checker.last_collision

    if collision is None:
        return

    print(
        "Reason:",
        collision.get("reason")
    )

    for contact in collision.get(
        "contacts", []
    ):

        print(
            "Contact:",
            contact["geom1"],
            "<->",
            contact["geom2"]
        )

        print(
            "Penetration (mm):",
            contact["penetration"] * 1000
        )

    if "sample" in collision:

        print(
            "Trajectory sample:",
            collision["sample"]
        )

    if "q_deg" in collision:

        print(
            "Joint angles:",
            collision["q_deg"]
        )

    if "gripper_percent" in collision:

        print(
            "Gripper percent:",
            collision["gripper_percent"]
        )


def check_candidate(
    robot,
    checker,
    candidate,
    name
):

    q_home = robot.joint_angles()

    q_approach = candidate["q_approach"]
    q_grasp = candidate["q_grasp"]

    duration = robot.environment[
        "motion"
    ]["minimum_duration"]

    stages = [
        (
            "Home to approach",
            q_home,
            q_approach
        ),
        (
            "Approach to grasp",
            q_approach,
            q_grasp
        )
    ]

    for label, start, end in stages:

        trajectory = generate_trajectory(
            start,
            end,
            duration=duration,
            dt=robot.control_dt
        )

        safe = checker.trajectory_safe(
            trajectory,
            gripper=100.0,
            target=name,
            allow_target_contact=False
        )

        if not safe:
            return False, label

    safe = checker.gripper_motion_safe(
        q_grasp,
        start_percent=100.0,
        end_percent=0.0,
        target=name
    )

    if not safe:
        return False, "Gripper closing"

    return True, "Passed"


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

        planner = GraspPlanner(robot)

        checker = CollisionChecker(
            support_z=planner.surface_z,
            robot=robot
        )

        print("===== COLLISION CHECKER =====")

        print(
            "Robot bodies:",
            len(checker.robot_bodies)
        )

        print(
            "Object bodies:",
            checker.object_bodies
        )

        print(
            "Support surface Z:",
            checker.support_z
        )

        print("\n===== HOME CONFIGURATION =====")

        home_safe = checker.configuration_safe(
            robot.joint_angles(),
            gripper=100.0
        )

        print("Home safe:", home_safe)

        if not home_safe:

            print_collision(checker)

            print(
                "Resolve initial contacts "
                "before testing trajectories."
            )

            return

        passed = 0

        for name, config in robot.objects.items():

            print(
                f"\n===== {name.upper()} =====",
                flush=True
            )

            candidates = planner.generate_candidates(
                name, config
            )

            print(
                "Kinematic candidates:",
                len(candidates)
            )

            safe_candidates = []

            rejected = {
                "Home to approach": 0,
                "Approach to grasp": 0,
                "Gripper closing": 0
            }

            for index, candidate in enumerate(
                candidates, 1
            ):

                safe, stage = check_candidate(
                    robot,
                    checker,
                    candidate,
                    name
                )

                if safe:

                    safe_candidates.append(
                        candidate
                    )

                else:

                    rejected[stage] += 1

                    if index == 1:

                        print(
                            "\nBest original candidate "
                            "rejected at:",
                            stage
                        )

                        print_collision(checker)

            print("\nRejection counts:")

            for stage, count in rejected.items():

                print(f"{stage}: {count}")

            print(
                "\nCollision-screened candidates:",
                len(safe_candidates)
            )

            if not safe_candidates:

                print("Result: FAILED")

                continue

            best = safe_candidates[0]

            print("Result: PASSED")
            print("Score:", best["score"])
            print("Pitch:", best["pitch"])
            print("Yaw offset:", best["yaw_offset"])

            print(
                "Joint margin (deg):",
                best["joint_limit_margin_deg"]
            )

            print(
                "Grasp clearance (mm):",
                best["clearance"] * 1000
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
            f"Objects passing collision screening: "
            f"{passed}/{len(robot.objects)}"
        )

    finally:
        robot.close()


if __name__ == "__main__":
    main()