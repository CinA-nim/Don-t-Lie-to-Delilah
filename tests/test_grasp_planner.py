import numpy as np

from simulation.simulator import DelilahSimulator
from control.grasp_planner import GraspPlanner

from kinematics.forward_kinematics import (
    grasp_position,
    fingertip_position
)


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
                "Feasible grasp sequences:",
                len(candidates)
            )

            if not candidates:
                print("Result: FAILED")
                continue

            best = candidates[0]

            print("Result: PASSED")
            print("Score:", best["score"])
            print("Pitch:", best["pitch"])
            print("Yaw offset:", best["yaw_offset"])
            print("Jaw sign:", best["jaw_sign"])

            print(
                "Position error (mm):",
                best["position_error"] * 1000
            )

            print(
                "Direction error (deg):",
                best["direction_error"]
            )

            print(
                "Jaw error (deg):",
                best["jaw_error"]
            )

            print(
                "Approach distance (mm):",
                best["approach_distance"] * 1000
            )

            print(
                "Lift distance (mm):",
                best["lift_distance"] * 1000
            )

            print(
                "Minimum joint margin (deg):",
                best["joint_limit_margin_deg"]
            )

            print("\nApproach position:")
            print(best["approach"])

            print("Grasp position:")
            print(best["target"])

            print("Lift position:")
            print(best["lift"])

            print("\nApproach joints (deg):")
            print(np.degrees(best["q_approach"]))

            print("Grasp joints (deg):")
            print(np.degrees(best["q_grasp"]))

            print("Lift joints (deg):")
            print(np.degrees(best["q_lift"]))

            print(
                "\nFingertip clearance (mm):",
                (
                    fingertip_position(
                        best["q_grasp"]
                    )[2]
                    - planner.surface_z
                ) * 1000
            )

            print(
                "TCP clearance (mm):",
                (
                    grasp_position(
                        best["q_grasp"]
                    )[2]
                    - planner.surface_z
                ) * 1000
            )

            passed += 1

        print("\n===== FINAL RESULTS =====")

        print(
            f"Objects passed: "
            f"{passed}/{len(robot.objects)}"
        )

        if passed != len(robot.objects):
            raise SystemExit(1)

    finally:
        robot.close()


if __name__ == "__main__":
    main()