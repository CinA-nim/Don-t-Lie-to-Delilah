import argparse
import numpy as np

from simulation.simulator import DelilahSimulator
from tests.test_dino_extended_force import DinoExtendedForce


class DinoSlipStability(DinoExtendedForce):

    def __init__(self, robot, environment):

        super().__init__(robot, environment)

        self.slip_limit = 0.010
        self.rotation_limit = 5.0

        self.slip_history = []
        self.stability_window = 1.0
        self.maximum_slip_variation = 0.001

    def verify_stability(self):

        success = super().verify_stability()

        slip = self.reference.slip_error()

        self.slip_history.append(slip)

        return success

    def run_experiment(self):

        success = super().run_experiment()

        print("\n===== SLIP STABILITY SUMMARY =====")

        if not self.slip_history:

            print("No lift measurements available.")

            return False

        print(
            "Maximum recorded slip (mm):",
            max(self.slip_history) * 1000
        )

        print(
            "Final recorded slip (mm):",
            self.slip_history[-1] * 1000
        )

        required_steps = int(np.ceil(
            self.stability_window / self.robot.control_dt
        ))

        if not success:

            print("Base grasp verification failed.")

            return False

        if len(self.slip_history) < required_steps:

            print("Insufficient stability measurements.")

            return False

        recent = np.array(
            self.slip_history[-required_steps:]
        )

        slip_change = recent[-1] - recent[0]

        slip_variation = np.max(recent) - np.min(recent)

        print(
            "Final one-second slip change (mm):",
            slip_change * 1000
        )

        print(
            "Final one-second slip variation (mm):",
            slip_variation * 1000
        )

        print(
            "Maximum allowed variation (mm):",
            self.maximum_slip_variation * 1000
        )

        stabilized = (
            slip_variation <= self.maximum_slip_variation
        )

        print("Slip stabilized:", stabilized)

        result = success and stabilized

        print("Complete stability verification:", result)

        return result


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

        experiment = DinoSlipStability(
            robot,
            robot.environment
        )

        print("\n===== SLIP STABILITY EXPERIMENT =====")

        print(
            "Relative slip limit (mm):",
            experiment.slip_limit * 1000
        )

        print(
            "Relative rotation limit (deg):",
            experiment.rotation_limit
        )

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