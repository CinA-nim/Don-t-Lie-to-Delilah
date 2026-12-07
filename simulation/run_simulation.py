import argparse
import signal
import numpy as np

from .simulator import DelilahSimulator
from .plan_cache import (
    load_cached_candidate,
    save_cached_candidate,
    scene_fingerprint
)
from control.pick_and_place import PickAndPlace

from kinematics.forward_kinematics import (
    fingertip_position,
    grasp_position
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--object",
        default="all",
        help="Object to pick and place, or 'all' for the configured sequence."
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

    previous_sigint_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, signal.default_int_handler)

    robot = None
    selected = []
    results = {}

    try:
        robot = DelilahSimulator(
            view=args.view,
            seed=args.seed
        )

        if args.object == "all":
            selected = list(robot.objects)
        else:
            name = robot.aliases.get(args.object, args.object)
            if name not in robot.objects:
                print(f"Unknown target: {args.object}")
                return False
            selected = [name]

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
        print("Targets:", ", ".join(selected))
        print("Seed:", args.seed)
        print("FK error (mm):", fk_error * 1000)
        print("TCP error (mm):", tcp_error * 1000)

        if fk_error > 0.003 or tcp_error > 0.003:
            raise RuntimeError(
                "Kinematic calibration error"
            )

        initial_object_states = {
            object_name: robot.object_state(object_name)
            for object_name in robot.objects
        }
        fingerprints = {
            name: scene_fingerprint(
                args.seed,
                robot.objects,
                robot.environment,
                initial_object_states,
                object_name=name
            )
            for name in selected
        }

        for index, name in enumerate(selected, start=1):
            fingerprint = fingerprints[name]
            preferred_grasp = load_cached_candidate(name, fingerprint)
            print(
                f"\n===== OBJECT {index}/{len(selected)}: {name} =====",
                flush=True
            )
            if preferred_grasp is not None:
                print("Saved successful plan found for this scene.")

            controller = PickAndPlace(
                robot,
                robot.environment,
                preferred_plan=preferred_grasp
            )
            results[name] = controller.execute(
                name,
                robot.objects[name]
            )
            if (
                results[name]
                and controller.selected_grasp is not None
                and controller.selected_delivery is not None
            ):
                save_cached_candidate(
                    name,
                    fingerprint,
                    {
                        "grasp": controller.selected_grasp,
                        "delivery": controller.selected_delivery
                    }
                )
                print("Saved successful plan for future runs.")

            print(
                f"Delivery successful for {name}: {results[name]}"
            )
            if not results[name]:
                print("Stopping after the first failed placement.")
                break

        if args.view:

            print("Close the viewer to exit.")

            while robot.sim.viewer_is_open():
                robot.step(realtime=True)

    except KeyboardInterrupt:

        print("\nSimulation stopped.")

    finally:
        try:
            if robot is not None:
                try:
                    robot.close()
                except KeyboardInterrupt:
                    print(
                        "\nInterrupt received during simulator shutdown.",
                        flush=True
                    )
        finally:
            signal.signal(
                signal.SIGINT,
                previous_sigint_handler
            )

    print("\n===== SEQUENCE SUMMARY =====")
    for name in selected:
        result = results.get(name)
        status = "PASSED" if result is True else (
            "FAILED" if result is False else "NOT RUN"
        )
        print(f"{name}: {status}")

    return bool(selected) and all(
        results.get(name) is True for name in selected
    )


if __name__ == "__main__":

    raise SystemExit(
        0 if main() else 1
    )