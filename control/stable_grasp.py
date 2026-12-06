import numpy as np
import mujoco

from control.pick_and_place import PickAndPlace
from control.carried_object import CarriedObject
from kinematics.forward_kinematics import grasp_transform
from kinematics.inverse_kinematics import inverse_kinematics


class StableGrasp(PickAndPlace):

    def __init__(self, robot, environment):
        super().__init__(robot, environment)

        self.minimum_force = 0.95
        self.desired_force = 1.2
        self.deadband_upper = 1.5
        self.upper_force = 2.0
        self.maximum_force = 4.0

        self.force_gain = 0.05
        self.maximum_adjustment = 0.05

        self.free_step = 0.5
        self.contact_step = 0.05
        self.near_distance = 0.005

        self.alignment_step = 0.00025
        self.alignment_limit = 0.003
        self.alignment_gap = 0.0001
        self.alignment_used = 0.0

        self.slip_limit = 0.005
        self.rotation_limit = 5.0

        self.closure_displacement_limit = 0.005
        self.closure_rotation_limit = 5.0

        self.hold_command = 100.0
        self.minimum_command = 0.0
        self.maximum_command = 100.0

        self.force_history = []
        self.stagnation_history = []

        self.maximum_slip = 0.0
        self.maximum_rotation = 0.0

        self.reference = None
        self.initial_position = None
        self.initial_rotation = None

        self.pad_names = [
            "Wrist_Roll_08c-v1_pad",
            "Moving_Jaw_08d-v1_pad"
        ]

        self.pad_ids = [
            mujoco.mj_name2id(
                self.robot.model,
                mujoco.mjtObj.mjOBJ_GEOM,
                name
            )
            for name in self.pad_names
        ]

        if min(self.pad_ids) < 0:
            raise RuntimeError("Gripper pads not found")

    def opening(self):
        return float(np.clip(
            self.robot.sim.get_state()["arm_position"][5],
            0.0,
            100.0
        ))

    def jaw_forces(self, name):
        contacts = self.target_contacts(name)

        return tuple(
            float(sum(
                c["normal_force"]
                for c in contacts
                if c["geometry"] == pad
            ))
            for pad in self.pad_names
        )

    def target_geoms(self, name):
        model = self.robot.model

        body_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            name
        )

        if body_id < 0:
            raise RuntimeError(f"Object not found: {name}")

        return [
            i for i in range(model.ngeom)
            if model.geom_bodyid[i] == body_id
            and (
                model.geom_contype[i] != 0
                or model.geom_conaffinity[i] != 0
            )
        ]

    def closest_surface(self, name, pad_index, data=None):
        model = self.robot.model

        if data is None:
            data = self.robot.data

        pad_id = self.pad_ids[pad_index]
        geoms = self.target_geoms(name)

        if not geoms:
            raise RuntimeError("No active target geometry")

        best_distance = 0.1
        best_witness = None
        best_geom = None

        for geom_id in geoms:

            witness = np.zeros(6)

            distance = float(mujoco.mj_geomDistance(
                model,
                data,
                pad_id,
                geom_id,
                0.1,
                witness
            ))

            if distance < best_distance:
                best_distance = distance
                best_witness = witness.copy()
                best_geom = geom_id

        return best_distance, best_witness, best_geom

    def jaw_distances(self, name):
        return tuple(
            self.closest_surface(name, i)[0]
            for i in range(2)
        )

    def rotation_error(self, R1, R2):
        value = np.clip(
            (np.trace(R1.T @ R2) - 1.0) / 2.0,
            -1.0,
            1.0
        )

        return float(np.degrees(np.arccos(value)))

    def stop(self, message):
        print("\nFAILED:", message)

        q = self.robot.joint_angles()

        command = (
            max(self.opening(), self.hold_command)
            if self.holding
            else 100.0
        )

        self.robot.command(q, command)

        return False

    def closure_safe(self, name):
        state = self.robot.object_state(name)

        displacement = np.linalg.norm(
            state["position"] - self.initial_position
        )

        rotation = self.rotation_error(
            self.initial_rotation,
            state["rotation"]
        )

        if displacement > self.closure_displacement_limit:
            print(
                "Closure displacement exceeded (mm):",
                displacement * 1000
            )
            return False

        if rotation > self.closure_rotation_limit:
            print(
                "Closure rotation exceeded (deg):",
                rotation
            )
            return False

        return True

    def force_safe(self, name):
        return max(self.jaw_forces(name)) <= self.maximum_force

    def recover_force(self, q, name):
        print("Excessive force: reducing closure")

        for _ in range(50):

            fixed, moving = self.jaw_forces(name)

            if max(fixed, moving) <= self.maximum_force:
                self.force_history = []
                self.stagnation_history = []

                print("Force recovered.")
                print("Fixed force (N):", fixed)
                print("Moving force (N):", moving)

                return True

            command = min(
                100.0,
                max(self.hold_command, self.opening()) + 0.1
            )

            if not self.checker.gripper_motion_safe(
                q,
                start_percent=self.opening(),
                end_percent=command,
                target=name
            ):
                return False

            self.hold_command = command

            self.robot.command(q, command)
            self.robot.step()

            if not self.monitor(
                name,
                self.checker,
                allow_target_contact=True
            ):
                return False

            if self.reference is None:

                if not self.closure_safe(name):
                    return False

            elif not self.verify_stability(
                name,
                check_force=False
            ):
                return False

        print("Unable to recover excessive force.")

        return False

    def alignment_candidate(self, name, q, gap, witness):
        if witness is None:
            return None

        direction_world = witness[3:] - witness[:3]
        length = np.linalg.norm(direction_world)

        if length < 1e-9:
            return None

        direction_world /= length

        direction_base = (
            self.robot.world_to_base(direction_world)
            - self.robot.world_to_base([0, 0, 0])
        )

        direction_base /= np.linalg.norm(direction_base)

        remaining = (
            self.alignment_limit - self.alignment_used
        )

        distance = min(
            self.alignment_step,
            remaining,
            max(0.0, gap - self.alignment_gap)
        )

        if distance < 0.00002:
            return None

        T = grasp_transform(q)
        position = T[:3, 3]
        rotation = T[:3, :3]

        target = position + distance * direction_base

        result = inverse_kinematics(
            target,
            q_initial=q,
            direction=rotation[:, 2].copy(),
            jaw_axis=rotation[:, 0].copy(),
            tolerance=0.00005,
            max_iterations=150,
            attempts=1
        )

        if result is None or not result["success"]:
            print("Alignment IK did not converge.")
            return None

        q_new = result["q"]

        joint_change = np.max(
            np.abs(np.degrees(q_new - q))
        )

        if joint_change > 1.0:
            print("Alignment joint change too large.")
            return None

        R_new = grasp_transform(q_new)[:3, :3]

        if self.rotation_error(rotation, R_new) > 1.0:
            print("Alignment orientation change too large.")
            return None

        opening = self.opening()

        for fraction in np.linspace(0, 1, 6):

            q_check = q + fraction * (q_new - q)

            if not self.checker.configuration_safe(
                q_check,
                gripper=opening,
                target=name,
                allow_target_contact=True
            ):
                print("Alignment path blocked.")
                return None

        self.checker.sync_state()
        self.checker.set_configuration(q_new, opening)

        predicted_gap = self.closest_surface(
            name,
            0,
            data=self.checker.data
        )[0]

        if predicted_gap >= gap - 0.00002:
            print("Alignment does not improve fixed gap.")
            return None

        if predicted_gap < -0.00005:
            print("Alignment predicts excessive penetration.")
            return None

        return q_new, distance

    def align_fixed_jaw(self, name):
        print("\n===== AUTOMATIC FIXED JAW ALIGNMENT =====")

        for _ in range(20):

            gap, witness, geom_id = self.closest_surface(
                name,
                0
            )

            fixed, moving = self.jaw_forces(name)

            print(
                f"Fixed gap: {gap * 1000:.4f} mm | "
                f"Alignment used: "
                f"{self.alignment_used * 1000:.4f} mm"
            )

            if gap <= self.alignment_gap or fixed > 0.05:
                print("Fixed jaw alignment established.")
                return True

            if self.alignment_used >= self.alignment_limit:
                print("Alignment budget exhausted.")
                return False

            q = self.robot.joint_angles()

            candidate = self.alignment_candidate(
                name,
                q,
                gap,
                witness
            )

            if candidate is None:
                return False

            q_new, distance = candidate

            jaw_command = max(
                self.hold_command,
                self.opening()
            )

            self.hold_command = jaw_command

            for fraction in np.linspace(0, 1, 6)[1:]:

                q_step = q + fraction * (q_new - q)

                self.robot.command(
                    q_step,
                    jaw_command
                )

                self.robot.step()

                if not self.monitor(
                    name,
                    self.checker,
                    allow_target_contact=True
                ):
                    return False

                if not self.closure_safe(name):
                    return False

                if not self.force_safe(name):
                    return False

            for _ in range(10):

                self.robot.command(
                    q_new,
                    jaw_command
                )

                self.robot.step()

                if not self.monitor(
                    name,
                    self.checker,
                    allow_target_contact=True
                ):
                    return False

                if not self.closure_safe(name):
                    return False

                if not self.force_safe(name):
                    return False

            self.alignment_used += distance

            new_gap = self.closest_surface(name, 0)[0]

            print(
                "Fixed gap after correction (mm):",
                new_gap * 1000
            )

            if new_gap <= self.alignment_gap:
                return True

            if new_gap >= gap - 0.00002:
                print("Physical alignment did not improve.")
                return False

        return False

    def feedback_command(self, name):
        fixed, moving = self.jaw_forces(name)

        self.force_history.append([fixed, moving])
        self.force_history = self.force_history[-5:]

        average = np.mean(
            self.force_history,
            axis=0
        )

        minimum = float(np.min(average))
        maximum = float(np.max(average))

        adjustment = 0.0

        if maximum > self.upper_force:

            adjustment = (
                self.force_gain
                * (maximum - self.deadband_upper)
            )

        elif minimum < self.minimum_force:

            adjustment = (
                -self.force_gain
                * (self.desired_force - minimum)
            )

        elif minimum > self.deadband_upper:

            adjustment = (
                self.force_gain
                * (minimum - self.desired_force)
            )

        adjustment = float(np.clip(
            adjustment,
            -self.maximum_adjustment,
            self.maximum_adjustment
        ))

        return float(np.clip(
            self.hold_command + adjustment,
            self.minimum_command,
            self.maximum_command
        ))

    def force_stagnation(self, name):
        fixed, moving = self.jaw_forces(name)

        self.stagnation_history.append([
            self.hold_command,
            min(fixed, moving)
        ])

        window = max(
            2,
            int(np.ceil(1.0 / self.robot.control_dt))
        )

        self.stagnation_history = (
            self.stagnation_history[-window:]
        )

        if len(self.stagnation_history) < window:
            return False

        history = np.asarray(
            self.stagnation_history
        )

        count = max(1, window // 5)

        closure = (
            history[0, 0] - history[-1, 0]
        )

        improvement = (
            np.mean(history[-count:, 1])
            - np.mean(history[:count, 1])
        )

        current_force = np.mean(
            history[-count:, 1]
        )

        stalled = (
            closure >= 0.5
            and improvement < 0.05
            and current_force < self.minimum_force
        )

        if stalled:

            print("Force stagnation detected.")
            print("Additional closure (%):", closure)
            print("Force improvement (N):", improvement)

        return bool(stalled)

    def feedback_step(self, q, name):
        if not self.force_safe(name):

            if not self.recover_force(
                self.robot.joint_angles(),
                name
            ):
                return False

        command = self.feedback_command(name)

        if not self.checker.gripper_motion_safe(
            q,
            start_percent=self.opening(),
            end_percent=command,
            target=name
        ):
            print("Unsafe feedback adjustment.")
            return False

        self.hold_command = command

        self.robot.command(q, command)
        self.robot.step()

        if not self.monitor(
            name,
            self.checker,
            allow_target_contact=True
        ):
            return False

        if not self.force_safe(name):

            if not self.recover_force(
                self.robot.joint_angles(),
                name
            ):
                return False

        if self.force_stagnation(name):
            return False

        return True

    def controlled_close(self, name):
        self.holding = True
        self.hold_command = self.opening()

        self.force_history = []
        self.stagnation_history = []

        q = self.robot.joint_angles()

        print("\n===== CONTROLLED CLOSURE =====")

        for i in range(3000):

            fixed, moving = self.jaw_forces(name)

            if not self.force_safe(name):

                if not self.recover_force(q, name):
                    return False

                fixed, moving = self.jaw_forces(name)

            if min(fixed, moving) >= self.minimum_force:

                opening = self.opening()

                self.hold_command = opening

                self.minimum_command = max(
                    0.0,
                    opening - 10.0
                )

                self.maximum_command = min(
                    100.0,
                    opening + 5.0
                )

                print("Both jaw contacts established.")
                print("Fixed force (N):", fixed)
                print("Moving force (N):", moving)
                print("Actual opening (%):", opening)

                break

            fixed_gap, moving_gap = (
                self.jaw_distances(name)
            )

            one_sided = (
                moving > 0.05
                and fixed < 0.02
                and fixed_gap > self.alignment_gap
            )

            if one_sided:

                print("One-sided contact detected.")
                print("Pausing closure for alignment.")

                self.hold_command = min(
                    100.0,
                    max(
                        self.hold_command,
                        self.opening()
                    ) + 0.2
                )

                self.robot.command(
                    q,
                    self.hold_command
                )

                for _ in range(5):

                    self.robot.step()

                    if not self.monitor(
                        name,
                        self.checker,
                        allow_target_contact=True
                    ):
                        return False

                    if not self.closure_safe(name):
                        return False

                    if not self.force_safe(name):
                        return False

                if not self.align_fixed_jaw(name):
                    print("One-sided contact correction failed.")
                    return False

                q = self.robot.joint_angles()
                continue

            near_contact = (
                moving_gap <= self.near_distance
                or max(fixed, moving) > 0.01
            )

            increment = (
                self.contact_step
                if near_contact
                else self.free_step
            )

            self.hold_command = max(
                0.0,
                self.hold_command - increment
            )

            self.robot.command(
                q,
                self.hold_command
            )

            self.robot.step()

            if not self.monitor(
                name,
                self.checker,
                allow_target_contact=True
            ):
                return False

            if not self.closure_safe(name):
                return False

            if not self.force_safe(name):

                if not self.recover_force(q, name):
                    return False

            if i % 20 == 0:

                fixed, moving = self.jaw_forces(name)

                print(
                    f"Closure {i:4d} | "
                    f"Command {self.hold_command:.3f}% | "
                    f"Fixed {fixed:.3f} N | "
                    f"Moving {moving:.3f} N | "
                    f"Fixed gap {fixed_gap * 1000:.3f} mm | "
                    f"Moving gap {moving_gap * 1000:.3f} mm"
                )

            if self.hold_command <= 0:

                if min(self.jaw_forces(name)) < self.minimum_force:
                    print("Insufficient gripping force.")
                    return False

        else:
            print("Closure timed out.")
            return False

        print("\n===== STABILIZING GRIP =====")

        stable_steps = 0

        required_steps = int(np.ceil(
            1.0 / self.robot.control_dt
        ))

        maximum_steps = int(np.ceil(
            8.0 / self.robot.control_dt
        ))

        for i in range(maximum_steps):

            if not self.feedback_step(q, name):
                return False

            if not self.closure_safe(name):
                return False

            fixed, moving = self.jaw_forces(name)

            stable = (
                min(fixed, moving) >= self.minimum_force
                and max(fixed, moving) <= self.upper_force
                and self.retained(name)
            )

            stable_steps = (
                stable_steps + 1 if stable else 0
            )

            if i % 10 == 0:

                print(
                    f"Hold {i:4d} | "
                    f"Command {self.hold_command:.3f}% | "
                    f"Fixed {fixed:.3f} N | "
                    f"Moving {moving:.3f} N | "
                    f"Stable {stable_steps}"
                )

            if stable_steps >= required_steps:

                print("Stable grip established.")

                self.stagnation_history = []

                return True

        print("Unable to establish stable grip.")

        return False

    def verify_stability(self, name, check_force=True):
        if self.reference is None:
            return False

        slip = self.reference.slip_error()

        _, predicted_rotation = (
            self.reference.predicted_pose(
                self.robot.data
            )
        )

        actual_rotation = (
            self.robot.object_state(name)["rotation"]
        )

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

        if not self.retained(name):
            print("Jaw contact lost.")
            return False

        if slip > self.slip_limit:
            print("Excessive slip (mm):", slip * 1000)
            return False

        if rotation > self.rotation_limit:
            print("Excessive rotation (deg):", rotation)
            return False

        if check_force:
            return self.force_safe(name)

        return True

    def corrected_lift(self, name, candidate):
        q_start = self.robot.joint_angles()

        T = grasp_transform(q_start)

        position = T[:3, 3]
        rotation = T[:3, :3]

        requested = float(
            candidate.get("lift_distance", 0.08)
        )

        distances = sorted(
            {
                requested,
                0.07,
                0.06
            },
            reverse=True
        )

        print("\n===== CORRECTED LIFT PLANNING =====")

        for distance in distances:

            target = position + np.array([
                0.0,
                0.0,
                distance
            ])

            result = inverse_kinematics(
                target,
                q_initial=q_start,
                direction=rotation[:, 2].copy(),
                jaw_axis=rotation[:, 0].copy(),
                tolerance=0.001,
                max_iterations=250,
                attempts=4
            )

            if result is None or not result["success"]:
                continue

            q_lift = result["q"]

            if self.rotation_error(
                rotation,
                grasp_transform(q_lift)[:3, :3]
            ) > 5.0:
                continue

            trajectory = self.motion.plan_cartesian_path(
                q_start,
                q_lift,
                gripper=self.opening(),
                target=name,
                allow_target_contact=True
            )

            if trajectory is None:
                continue

            print(
                "Corrected lift distance (mm):",
                distance * 1000
            )

            print(
                "Corrected lift IK error (mm):",
                result["error"] * 1000
            )

            return trajectory, q_lift

        return None

    def report(self, name, label):
        state = self.robot.object_state(name)

        fixed, moving = self.jaw_forces(name)

        displacement = np.linalg.norm(
            state["position"] - self.initial_position
        )

        rotation = self.rotation_error(
            self.initial_rotation,
            state["rotation"]
        )

        print(f"\n===== {label} =====")
        print("Object:", name)
        print("Fixed force (N):", fixed)
        print("Moving force (N):", moving)
        print("Command (%):", self.hold_command)
        print("Actual opening (%):", self.opening())
        print("Object displacement (mm):", displacement * 1000)
        print("Object rotation (deg):", rotation)

        print(
            "Alignment used (mm):",
            self.alignment_used * 1000
        )

        print(
            "Object lift (mm):",
            (
                state["position"][2]
                - self.initial_position[2]
            ) * 1000
        )

        fixed_gap, moving_gap = self.jaw_distances(name)

        print("Fixed gap (mm):", fixed_gap * 1000)
        print("Moving gap (mm):", moving_gap * 1000)

        if self.reference is not None:

            _, predicted_rotation = (
                self.reference.predicted_pose(
                    self.robot.data
                )
            )

            relative_rotation = self.rotation_error(
                predicted_rotation,
                state["rotation"]
            )

            print(
                "Relative slip (mm):",
                self.reference.slip_error() * 1000
            )

            print(
                "Relative rotation (deg):",
                relative_rotation
            )

        print("Object retained:", self.retained(name))

    def grasp_and_lift(self, name, config):
        self.holding = False
        self.reference = None

        self.alignment_used = 0.0
        self.maximum_slip = 0.0
        self.maximum_rotation = 0.0

        self.hold_command = 100.0
        self.minimum_command = 0.0
        self.maximum_command = 100.0

        self.force_history = []
        self.stagnation_history = []

        self.robot.set_gripper(100)
        self.robot.settle(1.0)

        state = self.robot.object_state(name)

        self.initial_position = state["position"].copy()
        self.initial_rotation = state["rotation"].copy()

        self.report(name, "INITIAL STATE")

        print("\n===== GRASP PLANNING =====")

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

        if self.position_error(
            candidate["q_approach"]
        ) > 0.005:
            return self.stop("Approach tracking error")

        if not self.execute_checked(
            approach,
            100,
            name,
            settle_time=1.0
        ):
            return self.stop("Grasp approach collision")

        if self.position_error(
            candidate["q_grasp"]
        ) > 0.005:
            return self.stop("Grasp tracking error")

        if not self.closure_safe(name):
            return self.stop("Object disturbed")

        self.report(name, "BEFORE ALIGNMENT")

        if not self.align_fixed_jaw(name):

            self.report(name, "FAILED ALIGNMENT")

            return self.stop("Automatic alignment failed")

        self.report(name, "AFTER ALIGNMENT")

        if not self.controlled_close(name):

            self.report(name, "FAILED CLOSURE")

            return self.stop("Stable closure failed")

        self.report(name, "AFTER CLOSURE")

        self.reference = CarriedObject(
            self.robot,
            name
        )

        initial_tcp = (
            self.robot.grasp_position().copy()
        )

        lift_plan = self.corrected_lift(
            name,
            candidate
        )

        if lift_plan is None:
            return self.stop("No corrected lift path")

        lift, q_lift = lift_plan

        print("\n===== CONTROLLED LIFT =====")

        for i, q in enumerate(lift["position"]):

            if not self.feedback_step(q, name):

                self.report(name, "FAILED LIFT")

                return self.stop("Lift feedback failed")

            if not self.verify_stability(name):

                self.report(name, "UNSTABLE LIFT")

                return self.stop("Lift stability failed")

            if i % 20 == 0:
                self.report(name, f"LIFT STEP {i}")

        print("\n===== STATIONARY HOLD =====")

        count = int(np.ceil(
            2.0 / self.robot.control_dt
        ))

        hold_slips = []

        self.stagnation_history = []

        for i in range(count):

            if not self.feedback_step(q_lift, name):

                self.report(name, "FAILED HOLD")

                return self.stop("Hold feedback failed")

            if not self.verify_stability(name):

                self.report(name, "UNSTABLE HOLD")

                return self.stop("Stationary hold failed")

            hold_slips.append(
                self.reference.slip_error()
            )

            if i % 20 == 0:
                self.report(name, f"HOLD STEP {i}")

        state = self.robot.object_state(name)

        lifted = (
            state["position"][2]
            - self.initial_position[2]
        )

        tcp_lift = (
            self.robot.grasp_position()[2]
            - initial_tcp[2]
        )

        tracking_error = self.position_error(q_lift)

        fixed, moving = self.jaw_forces(name)

        window = int(np.ceil(
            1.0 / self.robot.control_dt
        ))

        slip_variation = float(
            np.ptp(hold_slips[-window:])
        )

        success = (
            lifted >= 0.05
            and self.retained(name)
            and self.maximum_slip <= self.slip_limit
            and self.maximum_rotation <= self.rotation_limit
            and tracking_error <= 0.005
            and min(fixed, moving) >= self.minimum_force
            and max(fixed, moving) <= self.upper_force
            and slip_variation <= 0.001
        )

        self.report(name, "FINAL STATE")

        print("\n===== STABLE GRASP SUMMARY =====")
        print("Object:", name)
        print("TCP lift (mm):", tcp_lift * 1000)
        print("Object lift (mm):", lifted * 1000)
        print("Tracking error (mm):", tracking_error * 1000)
        print("Alignment used (mm):", self.alignment_used * 1000)
        print("Maximum slip (mm):", self.maximum_slip * 1000)
        print("Maximum rotation (deg):", self.maximum_rotation)

        print(
            "Final hold slip variation (mm):",
            slip_variation * 1000
        )

        print("Fixed force (N):", fixed)
        print("Moving force (N):", moving)
        print("Stable grasp passed:", success)

        return bool(success)
