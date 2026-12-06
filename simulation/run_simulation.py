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
        default="sunflower"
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

    try:
        name = robot.aliases.get(
            args.object,
            args.object
        )

        if name not in robot.objects:
            raise ValueError("Unknown target object")

        q = robot.joint_angles()

        fk_error = np.linalg.norm(
            fingertip_position(q)
            - robot.fingertip_position()
        )

        tcp_error = np.linalg.norm(
            grasp_position(q)
            - robot.grasp_position()
        )

        print("Target:", name)
        print("FK error:", fk_error, "m")
        print("TCP error:", tcp_error, "m")

        if fk_error > 0.003 or tcp_error > 0.003:
            raise RuntimeError(
                "Kinematic calibration must be corrected "
                "before executing motion"
            )

        robot.settle(1.0)

        controller = PickAndPlace(
            robot,
            robot.environment
        )

        success = controller.execute(
            name,
            robot.objects[name]
        )

        print("Delivery successful:", success)

        if args.view:
            while robot.sim.viewer_is_open():
                robot.step(realtime=True)

    finally:
        robot.close()


if __name__ == "__main__":
    main()