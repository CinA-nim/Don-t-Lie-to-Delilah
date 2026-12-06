import argparse
import numpy as np

from simulation.simulator import DelilahSimulator
from tests.test_dino_relaxed_closure import DinoRelaxedClosure


class DinoProportionalForce(DinoRelaxedClosure):

    def __init__(self, robot, environment):

        super().__init__(robot, environment)

        self.minimum_force = 1.0
        self.desired_force = 1.5
        self.upper_force = 2.0
        self.maximum_force = 4.0

        self.force_gain = 0.05
        self.maximum_adjustment = 0.05

    def feedback_command(self):

        fixed, moving = self.jaw_forces()

        self.force_history.append([fixed, moving])
        self.force_history = self.force_history[-5:]

        average = np.mean(
            self.force_history,
            axis=0
        )

        minimum = float(np.min(average))
        maximum = float(np.max(average))

        error = self.desired_force - minimum

        adjustment = -self.force_gain * error

        if maximum > self.maximum_force:

            adjustment = self.maximum_adjustment

        adjustment = float(np.clip(
            adjustment,
            -self.maximum_adjustment,
            self.maximum_adjustment
        ))

        self.hold_command = float(np.clip(
            self.hold_command + adjustment,
            self.minimum_command,
            100.0
        ))

        return self.hold_command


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

        experiment = DinoProportionalForce(
            robot,
            robot.environment
        )

        print("\n===== PROPORTIONAL FORCE EXPERIMENT =====")

        print(
            "Desired force (N):",
            experiment.desired_force
        )

        print(
            "Minimum force (N):",
            experiment.minimum_force
        )

        print(
            "Proportional gain:",
            experiment.force_gain
        )

        print(
            "Closure displacement limit (mm):",
            experiment.closure_displacement_limit * 1000
        )

        print(
            "Closure rotation limit (deg):",
            experiment.closure_rotation_limit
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