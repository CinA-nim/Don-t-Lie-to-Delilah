import argparse

from simulation.simulator import DelilahSimulator
from tests.test_dino_proportional_force import DinoProportionalForce


class DinoExtendedForce(DinoProportionalForce):

    def __init__(self, robot, environment):

        super().__init__(robot, environment)

        self.lift_adjustment = 8.0
        self.initial_contact_opening = None
        self.lift_limit_updated = False

    def controlled_close(self):

        success = super().controlled_close()

        if success:

            self.initial_contact_opening = (
                self.minimum_command + 3.0
            )

            print("\n===== CLOSURE VERIFIED =====")

            print(
                "Initial contact opening (%):",
                self.initial_contact_opening
            )

            print(
                "Closure minimum command (%):",
                self.minimum_command
            )

        return success

    def feedback_step(self, q):

        if (
            self.reference is not None
            and self.initial_contact_opening is not None
            and not self.lift_limit_updated
        ):

            self.minimum_command = max(
                0.0,
                self.initial_contact_opening
                - self.lift_adjustment
            )

            self.lift_limit_updated = True

            print("\n===== EXTENDED LIFT ADJUSTMENT =====")

            print(
                "New minimum command (%):",
                self.minimum_command
            )

            print(
                "Maximum lift adjustment:",
                self.lift_adjustment
            )

        return super().feedback_step(q)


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

        experiment = DinoExtendedForce(
            robot,
            robot.environment
        )

        print("\n===== EXTENDED FORCE EXPERIMENT =====")

        print(
            "Desired force (N):",
            experiment.desired_force
        )

        print(
            "Lift adjustment allowance:",
            experiment.lift_adjustment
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