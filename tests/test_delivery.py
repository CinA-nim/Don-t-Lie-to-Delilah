import argparse
import numpy as np

from simulation.simulator import DelilahSimulator
from control.pick_and_place import PickAndPlace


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

    np.set_printoptions(
        precision=4,
        suppress=True
    )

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
                f"Unknown object: {name}"
            )

        initial_base = np.asarray(
            robot.sim.get_state()["base_pose"]
        ).copy()

        print("\n===== DELILAH DELIVERY TEST =====")
        print("Target:", name)
        print("Seed:", args.seed)

        print(
            "Initial object position:",
            robot.object_state(name)["position"]
        )

        controller = PickAndPlace(
            robot,
            robot.environment
        )

        success = controller.execute(
            name,
            robot.objects[name]
        )

        final_base = np.asarray(
            robot.sim.get_state()["base_pose"]
        )

        base_displacement = np.linalg.norm(
            final_base[:2] - initial_base[:2]
        )

        print("\n===== FINAL RESULTS =====")

        print(
            "Final object position:",
            robot.object_state(name)["position"]
        )

        print(
            "Base displacement (mm):",
            base_displacement * 1000
        )

        success = (
            success
            and base_displacement < 0.001
        )

        print(
            "Delivery result:",
            "PASSED" if success else "FAILED"
        )

        if args.view:

            print("\nClose the viewer to exit.")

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