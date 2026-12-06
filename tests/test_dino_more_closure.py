import argparse

from simulation.simulator import DelilahSimulator
from tests.test_dino_slip_stability import DinoSlipStability


class DinoMoreClosure(DinoSlipStability):

    def __init__(self, robot, environment):

        super().__init__(robot, environment)

        self.lift_adjustment = 20.0


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--view", action="store_true")
    args = parser.parse_args()

    robot = DelilahSimulator(
        view=args.view,
        seed=args.seed
    )

    try:

        experiment = DinoMoreClosure(
            robot,
            robot.environment
        )

        print("\n===== MORE CLOSURE EXPERIMENT =====")
        print("Lift adjustment:", experiment.lift_adjustment)

        result = experiment.run_experiment()

        print("\nExperiment result:", result)

        if args.view:

            print("Close viewer to exit.")

            while robot.sim.viewer_is_open():
                robot.step()

    finally:

        robot.close()


if __name__ == "__main__":
    main()