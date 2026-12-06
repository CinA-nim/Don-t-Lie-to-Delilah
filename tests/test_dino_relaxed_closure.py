import argparse

from simulation.simulator import DelilahSimulator
from tests.test_dino_adaptive_force import DinoAdaptiveForce


class DinoRelaxedClosure(DinoAdaptiveForce):

    def __init__(self, robot, environment):

        super().__init__(robot, environment)

        self.closure_displacement_limit = 0.010
        self.closure_rotation_limit = 10.0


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

    robot = DelilahSimulator(
        view=args.view,
        seed=args.seed
    )

    try:

        experiment = DinoRelaxedClosure(
            robot,
            robot.environment
        )

        print("\n===== RELAXED CLOSURE EXPERIMENT =====")

        print(
            "Closure displacement limit (mm):",
            experiment.closure_displacement_limit * 1000
        )

        print(
            "Closure rotation limit (deg):",
            experiment.closure_rotation_limit
        )

        print(
            "Lift slip limit (mm):",
            experiment.slip_limit * 1000
        )

        print(
            "Lift rotation limit (deg):",
            experiment.rotation_limit
        )

        result = experiment.run_experiment()

        print("\nExperiment result:", result)

        if args.view:

            print("Close the viewer to exit.")

            while robot.sim.viewer_is_open():
                robot.step()

    finally:

        robot.close()


if __name__ == "__main__":
    main()