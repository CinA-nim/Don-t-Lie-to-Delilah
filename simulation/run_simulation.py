import argparse
import numpy as np

from .simulator import DelilahSimulator
from control.pick_and_place import PickAndPlace

from kinematics.forward_kinematics import (
    fingertip_position,
    grasp_position
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--object",
        default="tissues"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--view",
        action="store_true"
    )

    args = parser.parse_args()

    robot = DelilahSimulator(
        view=args.view,
        seed=args.seed
    )

    success = False

    try:

        name = robot.aliases.get(
            args.object,
            args.object
        )

        if name not in robot.objects:
            raise ValueError(
                f"Unknown target: {name}"
            )

        q = robot.joint_angles()

        fk_error = np.linalg.norm(
            fingertip_position(q)
            - robot.fingertip_position()
        )

        tcp_error = np.linalg.norm(
            grasp_position(q)
            - robot.grasp_position()
        )

        print("\n===== DELILAH SIMULATION =====")
        print("Target:", name)
        print("Seed:", args.seed)
        print("FK error (mm):", fk_error * 1000)
        print("TCP error (mm):", tcp_error * 1000)

        if fk_error > 0.003 or tcp_error > 0.003:
            raise RuntimeError(
                "Kinematic calibration error"
            )

        controller = PickAndPlace(
            robot,
            robot.environment
        )

        success = controller.execute(
            name,
            robot.objects[name]
        )

        print("\nDelivery successful:", success)

        if args.view:

            print("Close the viewer to exit.")

            while robot.sim.viewer_is_open():
                robot.step(realtime=True)

    except KeyboardInterrupt:

        print("\nSimulation stopped.")

    finally:

        robot.close()

    return success


if __name__ == "__main__":

    raise SystemExit(
        0 if main() else 1
    )