import argparse
import numpy as np

from simulation.simulator import DelilahSimulator
from control.carried_object import CarriedObject
from tests.test_dino_lift import DinoLiftDiagnostic
from kinematics.forward_kinematics import grasp_position


class DinoControlledGrasp(DinoLiftDiagnostic):

    def __init__(self, robot, environment):

        super().__init__(robot, environment)

        self.hold_command = 100.0
        self.minimum_force = 1.0
        self.preload = 0.5
        self.slip_limit = 0.005
        self.rotation_limit = 5.0

    def controlled_close(self):

        q = self.robot.joint_angles()
        command = 100.0

        self.holding = True

        print("\n===== CONTROLLED CLOSURE =====")

        for i in range(1000):

            fixed, moving = self.jaw_forces()

            if min(fixed, moving) >= self.minimum_force:

                self.hold_command = np.clip(
                    self.opening() - self.preload,
                    0.0,
                    100.0
                )

                print("Both jaw contacts detected.")
                print("Fixed force (N):", fixed)
                print("Moving force (N):", moving)
                print("Hold command (%):", self.hold_command)

                break

            step = 0.1 if max(fixed, moving) > 0.01 else 0.5

            command = max(0.0, command - step)

            self.robot.command(q, command)
            self.robot.step()

            if not self.monitor(
                "dino",
                self.checker,
                allow_target_contact=True
            ):
                return False

            if i % 20 == 0:

                print(
                    f"Step {i} | "
                    f"Command {command:.3f}% | "
                    f"Actual {self.opening():.3f}% | "
                    f"Fixed {fixed:.4f} N | "
                    f"Moving {moving:.4f} N"
                )

            if command <= 0:
                return False

        else:
            return False

        print("\n===== GRASP HOLD TEST =====")

        stable_steps = 0

        for i in range(100):

            self.robot.command(q, self.hold_command)
            self.robot.step()

            if not self.monitor(
                "dino",
                self.checker,
                allow_target_contact=True
            ):
                return False

            fixed, moving = self.jaw_forces()

            if min(fixed, moving) >= self.minimum_force:
                stable_steps += 1
            else:
                stable_steps = 0

            if i % 10 == 0:

                print(
                    f"Hold step {i} | "
                    f"Opening {self.opening():.3f}% | "
                    f"Fixed {fixed:.4f} N | "
                    f"Moving {moving:.4f} N"
                )

        print("Final consecutive stable steps:", stable_steps)

        return stable_steps >= 25

    def stable_grasp(self):

        slip = self.reference.slip_error()

        _, predicted_rotation = self.reference.predicted_pose(
            self.robot.data
        )

        actual_rotation = self.robot.object_state(
            "dino"
        )["rotation"]

        rotation_error = self.rotation_error(
            predicted_rotation,
            actual_rotation
        )

        if not self.retained("dino"):

            print("Jaw contact lost.")
            return False

        if slip > self.slip_limit:

            print("Excessive slip (mm):", slip * 1000)
            return False

        if rotation_error > self.rotation_limit:

            print("Excessive rotation (deg):", rotation_error)
            return False

        return True

    def stop(self, message):

        print("FAILED:", message)

        self.robot.command(
            self.robot.joint_angles(),
            self.hold_command if self.holding else 100
        )

        return False

    def run_experiment(self):

        name = "dino"
        config = self.robot.objects[name]

        self.robot.set_gripper(100)
        self.robot.settle(1.0)

        state = self.robot.object_state(name)

        self.initial_object = state["position"].copy()
        self.initial_rotation = state["rotation"].copy()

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

        if self.position_error(candidate["q_approach"]) > 0.005:
            return self.stop("Approach tracking error")

        if not self.execute_checked(
            approach,
            100,
            name,
            settle_time=1.0
        ):
            return self.stop("Grasp approach collision")

        if self.position_error(candidate["q_grasp"]) > 0.005:
            return self.stop("Grasp tracking error")

        before_close = self.robot.object_state(name)["position"]

        if np.linalg.norm(
            before_close - self.initial_object
        ) > 0.005:

            return self.stop("Object disturbed")

        self.report("BEFORE CLOSURE")

        closure_success = self.controlled_close()

        self.report("AFTER CONTROLLED CLOSURE")

        if not closure_success:
            return self.stop("Controlled closure failed")

        self.reference = CarriedObject(
            self.robot,
            name
        )

        self.lift_tcp = self.robot.grasp_position().copy()

        self.lift_object = self.robot.object_state(
            name
        )["position"].copy()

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

        print("\n===== CONTROLLED LIFT =====")

        print(
            "Planned lift (mm):",
            (planned_lift[2] - self.lift_tcp[2]) * 1000
        )

        max_slip = 0.0

        for i, q in enumerate(lift["position"]):

            self.robot.command(q, self.hold_command)
            self.robot.step()

            if not self.monitor(
                name,
                self.checker,
                allow_target_contact=True
            ):
                return self.stop("Collision during lift")

            max_slip = max(
                max_slip,
                self.reference.slip_error()
            )

            if i % 10 == 0:
                self.report(f"LIFT STEP {i}")

            if not self.stable_grasp():

                self.report("UNSTABLE LIFT")

                return self.stop("Grasp stability failed")

        print("\n===== STATIONARY HOLD =====")

        count = int(np.ceil(
            2.0 / self.robot.control_dt
        ))

        for i in range(count):

            self.robot.step()

            if not self.monitor(
                name,
                self.checker,
                allow_target_contact=True
            ):
                return self.stop("Collision during hold")

            max_slip = max(
                max_slip,
                self.reference.slip_error()
            )

            if i % 20 == 0:
                self.report(f"HOLD STEP {i}")

            if not self.stable_grasp():

                self.report("UNSTABLE HOLD")

                return self.stop("Stationary hold failed")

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

        print("\n===== EXPERIMENT SUMMARY =====")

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

        print("Maximum slip (mm):", max_slip * 1000)
        print("Hold command (%):", self.hold_command)
        print("Actual opening (%):", self.opening())
        print("Object retained:", self.retained(name))

        success = (
            lifted >= 0.05
            and self.retained(name)
            and max_slip <= self.slip_limit
            and tracking_error <= 0.005
        )

        print("Controlled grasp passed:", success)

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

        experiment = DinoControlledGrasp(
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