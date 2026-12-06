import argparse
import numpy as np

from simulation.simulator import DelilahSimulator
from control.pick_and_place import PickAndPlace
from control.carried_object import CarriedObject
from kinematics.forward_kinematics import grasp_position


class DinoLiftDiagnostic(PickAndPlace):

    def __init__(self, robot, environment):

        super().__init__(robot, environment)

        self.initial_object = None
        self.initial_rotation = None
        self.lift_tcp = None
        self.lift_object = None
        self.reference = None

    def jaw_forces(self):

        contacts = self.target_contacts("dino")

        fixed = sum(
            c["normal_force"]
            for c in contacts
            if c["geometry"] == "Wrist_Roll_08c-v1_pad"
        )

        moving = sum(
            c["normal_force"]
            for c in contacts
            if c["geometry"] == "Moving_Jaw_08d-v1_pad"
        )

        return fixed, moving

    def opening(self):

        return float(
            self.robot.sim.get_state()["arm_position"][5]
        )

    def rotation_error(self, R1, R2):

        R = R1.T @ R2

        value = np.clip(
            (np.trace(R) - 1) / 2,
            -1.0,
            1.0
        )

        return np.degrees(np.arccos(value))

    def report(self, label):

        state = self.robot.object_state("dino")
        position = state["position"]
        rotation = state["rotation"]

        tcp = self.robot.grasp_position()

        fixed, moving = self.jaw_forces()

        displacement = np.linalg.norm(
            position - self.initial_object
        )

        print(f"\n--- {label} ---")

        print(
            "Object position (mm):",
            np.round(position * 1000, 4)
        )

        print(
            "TCP position (mm):",
            np.round(tcp * 1000, 4)
        )

        print(
            "Object displacement (mm):",
            displacement * 1000
        )

        print(
            "Object rotation (deg):",
            self.rotation_error(
                self.initial_rotation,
                rotation
            )
        )

        print(
            "Object height change (mm):",
            (position[2] - self.initial_object[2]) * 1000
        )

        print("Fixed jaw force (N):", fixed)
        print("Moving jaw force (N):", moving)
        print("Gripper opening (%):", self.opening())
        print("Both contacts:", self.retained("dino"))

        if self.reference is not None:

            _, predicted_rotation = (
                self.reference.predicted_pose(
                    self.robot.data
                )
            )

            print(
                "TCP lift (mm):",
                (tcp[2] - self.lift_tcp[2]) * 1000
            )

            print(
                "Object lift since closure (mm):",
                (position[2] - self.lift_object[2]) * 1000
            )

            print(
                "Relative slip (mm):",
                self.reference.slip_error() * 1000
            )

            print(
                "Relative rotation (deg):",
                self.rotation_error(
                    predicted_rotation,
                    rotation
                )
            )

    def run_diagnostic(self):

        name = "dino"
        config = self.robot.objects[name]

        self.robot.set_gripper(100)
        self.robot.settle(1.0)

        state = self.robot.object_state(name)

        self.initial_object = state["position"].copy()
        self.initial_rotation = state["rotation"].copy()

        print("\n===== DINO LIFT DIAGNOSTIC =====")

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
            "approach_distance",
            "lift_distance",
            "score"
        ]:

            if key in candidate:
                print(key, ":", candidate[key])

        planned_grasp = grasp_position(
            candidate["q_grasp"]
        )

        planned_lift = grasp_position(
            candidate["q_lift"]
        )

        print(
            "Planned TCP lift (mm):",
            (planned_lift[2] - planned_grasp[2]) * 1000
        )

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

        before_close = self.robot.object_state(
            name
        )["position"]

        if np.linalg.norm(
            before_close - self.initial_object
        ) > 0.005:

            return self.stop("Object disturbed")

        self.report("BEFORE CLOSURE")

        q_grasp = self.robot.joint_angles()

        self.holding = True

        print("\n===== CLOSURE =====")

        for i, percent in enumerate(
            np.linspace(100, 0, 101)
        ):

            self.robot.command(q_grasp, percent)
            self.robot.step()

            if not self.monitor(
                name,
                self.checker,
                allow_target_contact=True
            ):
                return self.stop("Gripper collision")

            if i % 10 == 0:

                fixed, moving = self.jaw_forces()

                print(
                    f"Closure step {i:3d} | "
                    f"Command {percent:.2f}% | "
                    f"Actual {self.opening():.3f}% | "
                    f"Fixed {fixed:.4f} N | "
                    f"Moving {moving:.4f} N"
                )

        self.robot.settle(2.0)

        self.report("AFTER CLOSURE")

        if not self.retained(name):
            return self.stop("Both jaw contacts not established")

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

        actual_gripper = self.opening()

        lift = self.motion.plan_cartesian_path(
            self.robot.joint_angles(),
            candidate["q_lift"],
            gripper=actual_gripper,
            target=name,
            allow_target_contact=True
        )

        if lift is None:
            return self.stop("No screened lift path")

        print("\n===== LIFT TRAJECTORY =====")

        print("Trajectory steps:", len(lift["position"]))
        print("Trajectory duration:", lift["duration"])

        print(
            "Planned lift from actual grasp (mm):",
            (planned_lift[2] - self.lift_tcp[2]) * 1000
        )

        max_slip = 0.0
        lost_contact_steps = 0

        for i, q in enumerate(lift["position"]):

            self.robot.command(q, 0)
            self.robot.step()

            if not self.monitor(
                name,
                self.checker,
                allow_target_contact=True
            ):
                return self.stop("Collision during lift")

            slip = self.reference.slip_error()

            max_slip = max(max_slip, slip)

            if not self.retained(name):
                lost_contact_steps += 1

            if i % 10 == 0 or i == len(lift["position"]) - 1:

                self.report(f"LIFT STEP {i}")

                print(
                    "Tracking error (mm):",
                    self.position_error(q) * 1000
                )

        print("\n===== LIFT SETTLING =====")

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
                return self.stop("Collision during settling")

            max_slip = max(
                max_slip,
                self.reference.slip_error()
            )

            if not self.retained(name):
                lost_contact_steps += 1

            if i % 20 == 0 or i == count - 1:
                self.report(f"SETTLING STEP {i}")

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

        print("\n===== DIAGNOSTIC SUMMARY =====")

        print(
            "Planned TCP lift (mm):",
            (planned_lift[2] - planned_grasp[2]) * 1000
        )

        print("Actual TCP lift (mm):", tcp_lift * 1000)

        print(
            "Actual object lift (mm):",
            lifted * 1000
        )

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
            max_slip * 1000
        )

        print(
            "Lost contact steps:",
            lost_contact_steps
        )

        print("Object retained:", self.retained(name))

        success = (
            lifted >= 0.05
            and self.retained(name)
        )

        print("Original lift criterion passed:", success)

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

        diagnostic = DinoLiftDiagnostic(
            robot,
            robot.environment
        )

        result = diagnostic.run_diagnostic()

        print("\nDiagnostic result:", result)

        if args.view:

            print("Close the viewer to exit.")

            while robot.sim.viewer_is_open():
                robot.step()

    finally:

        robot.close()


if __name__ == "__main__":
    main()