import argparse
import numpy as np

from unittest.mock import patch

from simulation.simulator import DelilahSimulator
from simulation.scene_builder import build_scene
from simulation.object_collision import apply_object_collision

from control.object_grasp_planner import ObjectGraspPlanner
from control.stable_grasp import StableGrasp


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--object",
        choices=["sunflower", "dino"],
        required=True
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

    def custom_scene(*scene_args, **scene_kwargs):

        spec = build_scene(
            *scene_args,
            **scene_kwargs
        )

        return apply_object_collision(
            spec,
            [args.object]
        )

    with patch(
        "simulation.simulator.build_scene",
        custom_scene
    ):

        robot = DelilahSimulator(
            view=args.view,
            seed=args.seed
        )

    try:

        print("\n===== SHARED STABLE GRASP TEST =====")
        print("Object:", args.object)
        print("Seed:", args.seed)
        print("Geometry: compound")

        print("\n===== OBJECT STABILITY CHECK =====")

        robot.settle(1.0)

        initial = robot.object_state(args.object)

        position = initial["position"].copy()

        robot.settle(3.0)

        final = robot.object_state(args.object)

        displacement = np.linalg.norm(
            final["position"] - position
        )

        upright_angle = np.degrees(
            np.arccos(
                np.clip(
                    final["rotation"][2, 2],
                    -1.0,
                    1.0
                )
            )
        )

        print(
            "Displacement (mm):",
            displacement * 1000
        )

        print(
            "Upright angle (deg):",
            upright_angle
        )

        stable = (
            displacement <= 0.005
            and upright_angle <= 5.0
        )

        print("Object initially stable:", stable)

        if stable:

            with patch(
                "control.adaptive_grasp.AdaptiveGraspPlanner",
                ObjectGraspPlanner
            ):

                controller = StableGrasp(
                    robot,
                    robot.environment
                )

                result = controller.grasp_and_lift(
                    args.object,
                    robot.objects[args.object]
                )

        else:

            print("Object geometry is unstable.")
            result = False

        print("\n===== TEST RESULT =====")
        print("Object:", args.object)
        print("Passed:", result)

        if args.view:

            print("Close viewer to exit.")

            while robot.sim.viewer_is_open():
                robot.step()

    finally:

        robot.close()


if __name__ == "__main__":
    main()
