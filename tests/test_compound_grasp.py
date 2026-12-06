import argparse

from unittest.mock import patch

from simulation.simulator import DelilahSimulator
from simulation.scene_builder import build_scene
from simulation.object_collision import (
    apply_object_collision
)

from control.object_grasp_planner import (
    ObjectGraspPlanner
)

from tests.test_dino_more_closure import (
    DinoMoreClosure
)


def custom_scene(*args, **kwargs):

    spec = build_scene(*args, **kwargs)

    apply_object_collision(
        spec,
        ["dino"]
    )

    return spec


def main():

    parser = argparse.ArgumentParser()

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

    with patch(
        "simulation.simulator.build_scene",
        custom_scene
    ):

        robot = DelilahSimulator(
            view=args.view,
            seed=args.seed
        )

    try:

        print("\n===== COMPOUND GRASP TEST =====")
        print("Object: dino")
        print("Geometry: compound")
        print("Nominal grasp height: 46 mm")

        with patch(
            "control.adaptive_grasp.AdaptiveGraspPlanner",
            ObjectGraspPlanner
        ) as planner_patch:

            experiment = DinoMoreClosure(
                robot,
                robot.environment
            )

            result = experiment.run_experiment()

        print("\n===== COMPOUND GRASP RESULT =====")
        print("Passed:", result)

        if args.view:

            print("Close viewer to exit.")

            while robot.sim.viewer_is_open():
                robot.step()

    finally:

        robot.close()


if __name__ == "__main__":
    main()