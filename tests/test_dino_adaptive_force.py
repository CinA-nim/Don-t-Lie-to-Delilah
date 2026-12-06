import argparse
import numpy as np

from simulation.simulator import DelilahSimulator
from control.carried_object import CarriedObject
from tests.test_dino_controlled_grasp import DinoControlledGrasp
from kinematics.forward_kinematics import grasp_position


class DinoAdaptiveForce(DinoControlledGrasp):

    def __init__(self, robot, environment):

        super().__init__(robot, environment)

        self.minimum_force = 1.0
        self.desired_force = 1.5
        self.upper_force = 2.0
        self.maximum_force = 4.0

        self.force_gain = 0.05
        self.maximum_adjustment = 0.05

        self.slip_limit = 0.005
        self.rotation_limit = 5.0

        self.closure_displacement_limit = 0.005
        self.closure_rotation_limit = 5.0

        self.hold_command = 100.0
        self.minimum_command = 0.0

        self.force_history = []
        self.maximum_slip = 0.0
        self.maximum_rotation = 0.0

    def closure_safe(self):

        state = self.robot.object_state("dino")

        displacement = np.linalg.norm(
            state["position"] - self.initial_object
        )

        rotation = self.rotation_error(
            self.initial_rotation,
            state["rotation"]
        )

        if displacement > self.closure_displacement_limit:

            print(
                "Excessive closure displacement (mm):",
                displacement * 1000
            )

            return False

        if rotation > self.closure_rotation_limit:

            print(
                "Excessive closure rotation (deg):",
                rotation
            )

            return False

        return True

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

        adjustment = 0.0

        if maximum > self.maximum_force:

            adjustment = self.maximum_adjustment

        elif minimum < self.minimum_force:

            adjustment = -self.force_gain * (
                self.desired_force - minimum
            )

        elif minimum > self.upper_force:

            adjustment = self.force_gain * (
                minimum - self.desired_force
            )

        adjustment = np.clip(
            adjustment,
            -self.maximum_adjustment,
            self.maximum_adjustment
        )

        self.hold_command = float(np.clip(
            self.hold_command + adjustment,
            self.minimum_command,
            100.0
        ))

        return self.hold_command

    def feedback_step(self, q):

        command = self.feedback_command()

        self.robot.command(q, command)
        self.robot.step()

        return self.monitor(
            "dino",
            self.checker,
            allow_target_contact=True
        )

    def controlled_close(self):

        q = self.robot.joint_angles()

        command = 100.0

        self.holding = True
        self.hold_command = command

        print("\n===== ADAPTIVE FORCE CLOSURE =====")

        for i in range(1500):

            fixed, moving = self.jaw_forces()

            if min(fixed, moving) >= self.minimum_force:

                self.hold_command = float(np.clip(
                    self.opening() - 0.5,
                    0.0,
                    100.0
                ))

                self.minimum_command = max(
                    0.0,
                    self.opening() - 3.0
                )

                print("Initial contact established.")
                print("Fixed force (N):", fixed)
                print("Moving force (N):", moving)
                print("Initial hold command:", self.hold_command)
                print("Minimum command:", self.minimum_command)

                break

            step = (
                0.1
                if max(fixed, moving) > 0.01
                else 0.5
            )

            command = max(0.0, command - step)

            self.hold_command = command

            self.robot.command(q, command)
            self.robot.step()

            if not self.monitor(
                "dino",
                self.checker,
                allow_target_contact=True
            ):
                return False

            if not self.closure_safe():
                return False

            if i % 20 == 0:

                print(
                    f"Closure {i:4d} | "
                    f"Command {command:.3f}% | "
                    f"Opening {self.opening():.3f}% | "
                    f"Fixed {fixed:.4f} N | "
                    f"Moving {moving:.4f} N"
                )

            if command <= 0:
                return False

        else:
            return False

        print("\n===== ADAPTIVE FORCE HOLD =====")

        self.force_history = []

        stable_steps = 0

        required_steps = int(np.ceil(
            1.0 / self.robot.control_dt
        ))

        maximum_steps = int(np.ceil(
            6.0 / self.robot.control_dt
        ))

        for i in range(maximum_steps):

            if not self.feedback_step(q):
                return False

            if not self.closure_safe():
                return False

            fixed, moving = self.jaw_forces()

            minimum = min(fixed, moving)
            maximum = max(fixed, moving)

            stable = (
                minimum >= self.minimum_force
                and minimum <= self.upper_force
                and maximum <= self.maximum_force
            )

            if stable:
                stable_steps += 1
            else:
                stable_steps = 0

            if i % 10 == 0:

                print(
                    f"Hold {i:4d} | "
                    f"Command {self.hold_command:.3f}% | "
                    f"Opening {self.opening():.3f}% | "
                    f"Fixed {fixed:.4f} N | "
                    f"Moving {moving:.4f} N | "
                    f"Stable {stable_steps}"
                )

            if stable_steps >= required_steps:

                print("Stable force established.")
                print("Hold command:", self.hold_command)

                return True

        print("Unable to maintain stable contact force.")

        return False

    def verify_stability(self):

        slip = self.reference.slip_error()

        _, predicted_rotation = (
            self.reference.predicted_pose(
                self.robot.data
            )
        )

        actual_rotation = self.robot.object_state(
            "dino"
        )["rotation"]

        rotation = self.rotation_error(
            predicted_rotation,
            actual_rotation
        )

        self.maximum_slip = max(
            self.maximum_slip,
            slip
        )

        self.maximum_rotation = max(
            self.maximum_rotation,
            rotation
        )

        if not self.retained("dino"):

            print("Jaw contact lost.")
            return False

        if slip > self.slip_limit:

            print(
                "Excessive relative slip (mm):",
                slip * 1000
            )

            return False

        if rotation > self.rotation_limit:

            print(
                "Excessive relative rotation (deg):",
                rotation
            )

            return False

        return True

    def run_experiment(self):

        name = "dino"
        config = self.robot.objects[name]

        self.robot.set_gripper(100)
        self.robot.settle(1.0)

        state = self.robot.object_state(name)

        self.initial_object = state["position"].copy()
        self.initial_rotation = state["rotation"].copy()

        print("\n===== DINO ADAPTIVE FORCE EXPERIMENT =====")

        self.report("INITIAL STATE")

        plan = self.find_grasp(name, config)

        if plan is None:
            return self.stop("No screened grasp found")

        candidate, home, approach = plan

        print("\n===== SELECTED CANDIDATE =====")

        for key in [
            "pitch",
            "yaw_offset",
            "jaw_sign",
            "height_offset",
            "depth_offset",
            "jaw_clearance",
            "lift_distance"
        ]:

            if key in candidate:
                print(key, ":", candidate[key])

        if not self.execute_checked(
            home,
            100,
            name,
            settle_time=1.0
        ):
            return self.stop("Approach collision")

        error = self.position_error(
            candidate["q_approach"]
        )

        if error > 0.005:
            return self.stop("Approach tracking error")

        if not self.execute_checked(
            approach,
            100,
            name,
            settle_time=1.0
        ):
            return self.stop("Grasp approach collision")

        error = self.position_error(
            candidate["q_grasp"]
        )

        if error > 0.005:
            return self.stop("Grasp tracking error")

        if not self.closure_safe():
            return self.stop("Object disturbed")

        self.report("BEFORE CLOSURE")

        success = self.controlled_close()

        self.report("AFTER ADAPTIVE CLOSURE")

        if not success:
            return self.stop("Adaptive closure failed")

        self.reference = CarriedObject(
            self.robot,
            name
        )

        self.lift_tcp = (
            self.robot.grasp_position().copy()
        )

        self.lift_object = (
            self.robot.object_state(name)["position"].copy()
        )

        lift = self.motion.plan_cartesian_path(
            self.robot.joint_angles(),
            candidate["q_lift"],
            gripper=self.opening(),
            target=name,
            allow_target_contact=True
        )

        if lift is None:
            return self.stop("No screened lift path")

        planned_lift = grasp_position(
            candidate["q_lift"]
        )

        print("\n===== ADAPTIVE FORCE LIFT =====")

        print(
            "Planned TCP lift (mm):",
            (planned_lift[2] - self.lift_tcp[2]) * 1000
        )

        print("Trajectory steps:", len(lift["position"]))

        for i, q in enumerate(lift["position"]):

            if not self.feedback_step(q):
                return self.stop("Collision during lift")

            if i % 10 == 0:

                self.report(f"LIFT STEP {i}")

                print(
                    "Hold command (%):",
                    self.hold_command
                )

            if not self.verify_stability():

                self.report("UNSTABLE LIFT")

                return self.stop("Lift stability failed")

        print("\n===== ADAPTIVE STATIONARY HOLD =====")

        q_hold = candidate["q_lift"].copy()

        count = int(np.ceil(
            2.0 / self.robot.control_dt
        ))

        for i in range(count):

            if not self.feedback_step(q_hold):
                return self.stop("Collision during hold")

            if i % 20 == 0:

                self.report(f"HOLD STEP {i}")

                print(
                    "Hold command (%):",
                    self.hold_command
                )

            if not self.verify_stability():

                self.report("UNSTABLE HOLD")

                return self.stop("Hold stability failed")

        self.report("FINAL STATE")

        final = self.robot.object_state(name)["position"]

        lifted = final[2] - self.initial_object[2]

        tcp_lift = (
            self.robot.grasp_position()[2]
            - self.lift_tcp[2]
        )

        tracking_error = self.position_error(
            candidate["q_lift"]
        )

        fixed, moving = self.jaw_forces()

        print("\n===== ADAPTIVE FORCE SUMMARY =====")

        print("Actual TCP lift (mm):", tcp_lift * 1000)
        print("Actual object lift (mm):", lifted * 1000)

        print(
            "Final tracking error (mm):",
            tracking_error * 1000
        )

        print(
            "Final relative slip (mm):",
            self.reference.slip_error() * 1000
        )

        print(
            "Maximum relative slip (mm):",
            self.maximum_slip * 1000
        )

        print(
            "Maximum relative rotation (deg):",
            self.maximum_rotation
        )

        print("Fixed jaw force (N):", fixed)
        print("Moving jaw force (N):", moving)

        print("Hold command (%):", self.hold_command)
        print("Actual opening (%):", self.opening())

        print("Object retained:", self.retained(name))

        success = (
            lifted >= 0.05
            and self.retained(name)
            and self.maximum_slip <= self.slip_limit
            and self.maximum_rotation <= self.rotation_limit
            and tracking_error <= 0.005
            and min(fixed, moving) >= self.minimum_force
            and min(fixed, moving) <= self.upper_force
            and max(fixed, moving) <= self.maximum_force
        )

        print("Adaptive force grasp passed:", success)

        return success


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

        experiment = DinoAdaptiveForce(
            robot,
            robot.environment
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