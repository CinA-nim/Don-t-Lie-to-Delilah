import numpy as np
import mujoco

from kinematics.forward_kinematics import (
    grasp_position,
    grasp_transform
)

from kinematics.inverse_kinematics import (
    inverse_kinematics
)

from .grasp_planner import GraspPlanner
from .collision_checker import CollisionChecker
from .motion_planner import MotionPlanner
from .carried_object import CarriedObject
from .delivery_planner import DeliveryPlanner


class PickAndPlace:

    def __init__(
        self,
        robot,
        environment,
        preferred_plan=None
    ):

        self.robot = robot
        self.environment = environment
        self.preferred_plan = preferred_plan
        self.selected_grasp = None
        self.selected_delivery = None

        self.grasp_planner = GraspPlanner(robot)

        self.checker = CollisionChecker(
            support_z=self.grasp_planner.surface_z,
            robot=robot
        )

        self.motion = MotionPlanner(
            robot,
            self.checker
        )

        self.home = np.zeros(5)
        self.holding = False
        self.released = False
        self.carried = None

    def target_contacts(self, name):

        model = self.robot.model
        data = self.robot.data

        target_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            name
        )

        contacts = []

        for i in range(data.ncon):

            contact = data.contact[i]

            g1 = int(contact.geom1)
            g2 = int(contact.geom2)

            if g1 < 0 or g2 < 0:
                continue

            b1 = int(model.geom_bodyid[g1])
            b2 = int(model.geom_bodyid[g2])

            if target_id not in (b1, b2):
                continue

            other = g2 if b1 == target_id else g1

            geometry = mujoco.mj_id2name(
                model,
                mujoco.mjtObj.mjOBJ_GEOM,
                other
            ) or f"geom_{other}"

            force = np.zeros(6)

            mujoco.mj_contactForce(
                model, data, i, force
            )

            contacts.append({
                "geometry": geometry,
                "normal_force": float(force[0]),
                "distance": float(contact.dist)
            })

        return contacts

    def retained(self, name):

        contacts = self.target_contacts(name)

        fixed = any(
            c["geometry"] == "Wrist_Roll_08c-v1_pad"
            and c["normal_force"] > 0.01
            for c in contacts
        )

        moving = any(
            c["geometry"] == "Moving_Jaw_08d-v1_pad"
            and c["normal_force"] > 0.01
            for c in contacts
        )

        return fixed and moving

    def position_error(self, q):

        return float(np.linalg.norm(
            grasp_position(q)
            - self.robot.grasp_position()
        ))

    def stop(self, message):

        print("FAILED:", message)

        if self.carried is not None:
            self.carried.release()

        self.robot.command(
            self.robot.joint_angles(),
            0 if self.holding else 100
        )

        return False

    def find_grasp(self, name, config):
        q_start = self.robot.joint_angles()

        preferred_grasp = (
            self.preferred_plan.get("grasp")
            if isinstance(self.preferred_plan, dict)
            else None
        )

        if preferred_grasp is not None:
            print("Trying saved successful grasp first.")
            try:
                cached = dict(preferred_grasp)

                for key in (
                    "q_approach",
                    "q_grasp",
                    "q_lift"
                ):
                    cached[key] = np.asarray(
                        cached[key],
                        dtype=float
                    )

                if any(
                    cached[key].shape != (5,)
                    or not np.all(np.isfinite(cached[key]))
                    for key in (
                        "q_approach",
                        "q_grasp",
                        "q_lift"
                    )
                ):
                    raise ValueError("Invalid cached joint configuration")

                plan = self.check_grasp_candidate(
                    name,
                    cached,
                    q_start,
                    1,
                    1
                )
                if plan is not None:
                    self.selected_grasp = cached
                    return plan
            except (KeyError, TypeError, ValueError) as error:
                print(f"Saved grasp is invalid; replanning: {error}")

            print("Saved grasp no longer passes checks; replanning.")

        candidates = self.grasp_planner.generate_candidates(
            name,
            config
        )
        print("Kinematic candidates:", len(candidates))

        for index, candidate in enumerate(candidates, 1):
            plan = self.check_grasp_candidate(
                name,
                candidate,
                q_start,
                index,
                len(candidates)
            )
            if plan is not None:
                self.selected_grasp = candidate
                return plan

        return None

    def check_grasp_candidate(
        self,
        name,
        candidate,
        q_start,
        index,
        count
    ):
        print(
            f"Checking candidate {index}/{count}",
            flush=True
        )

        q_approach = candidate["q_approach"]
        q_grasp = candidate["q_grasp"]

        if not self.checker.configuration_safe(
            q_approach,
            gripper=100,
            target=name
        ):
            return None

        if not self.checker.configuration_safe(
            q_grasp,
            gripper=100,
            target=name,
            allow_target_contact=True
        ):
            return None

        approach = self.motion.plan_cartesian_path(
            q_approach,
            q_grasp,
            gripper=100,
            target=name,
            allow_target_contact=True
        )

        if approach is None:
            return None

        if not self.checker.gripper_motion_safe(
            q_grasp,
            start_percent=100,
            end_percent=0,
            target=name
        ):
            return None

        home = self.motion.plan_joint_path(
            q_start,
            q_approach,
            gripper=100,
            target=name
        )

        if home is None:
            return None

        return candidate, home, approach

    def monitor(
        self,
        name,
        checker,
        allow_target_contact=False,
        carried=None
    ):

        checker.sync_state()

        collisions = checker.detect_collisions(
            target=name,
            allow_target_contact=allow_target_contact
        )

        if collisions:
            print("Unexpected collisions:", collisions)
            return False

        if carried is not None:

            if carried.slip_error() > 0.015:

                print("Excessive object slip detected.")
                return False

            if not self.retained(name):

                print("Object retention lost.")
                return False

        return True

    def execute_checked(
        self,
        trajectory,
        gripper,
        name,
        checker=None,
        allow_target_contact=False,
        carried=None,
        settle_time=0
    ):

        if checker is None:
            checker = self.checker

        for q in trajectory["position"]:

            self.robot.command(q, gripper)
            self.robot.step()

            if carried is not None:
                carried.synchronize_live_pose()

            if not self.monitor(
                name,
                checker,
                allow_target_contact,
                carried
            ):
                return False

        count = int(np.ceil(
            settle_time / self.robot.control_dt
        ))

        for _ in range(count):

            self.robot.step()

            if carried is not None:
                carried.synchronize_live_pose()

            if not self.monitor(
                name,
                checker,
                allow_target_contact,
                carried
            ):
                return False

        return True

    def grasp_and_lift(self, name, config):

        self.robot.set_gripper(100)
        self.robot.settle(1.0)

        initial = self.robot.object_state(
            name
        )["position"].copy()

        print("\n===== GRASP PLANNING =====")

        plan = self.find_grasp(name, config)

        if plan is None:
            return self.stop("No screened grasp found")

        candidate, home, approach = plan

        print("Pitch:", candidate["pitch"])
        print("Yaw offset:", candidate["yaw_offset"])

        print("\n===== APPROACH =====")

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

        print("Approach error (mm):", error * 1000)

        if error > 0.005:
            return self.stop("Approach tracking error")

        print("\n===== GRASP POSITION =====")

        if not self.execute_checked(
            approach,
            100,
            name,
            allow_target_contact=True,
            settle_time=1.0
        ):
            return self.stop("Grasp approach collision")

        error = self.position_error(
            candidate["q_grasp"]
        )

        print("Grasp error (mm):", error * 1000)

        if error > 0.005:
            return self.stop("Grasp tracking error")

        before_close = self.robot.object_state(
            name
        )["position"]

        displacement = np.linalg.norm(
            before_close - initial
        )

        print(
            "Object displacement (mm):",
            displacement * 1000
        )

        if displacement > 0.005:
            return self.stop("Object disturbed")

        print("\n===== CLOSING GRIPPER =====")

        q_grasp = self.robot.joint_angles()

        self.holding = True

        for percent in np.linspace(100, 0, 101):

            self.robot.command(q_grasp, percent)
            self.robot.step()

            if (
                self.carried is None
                and self.retained(name)
            ):
                self.carried = CarriedObject(
                    self.robot,
                    name
                )

            if self.carried is not None:
                self.carried.synchronize_live_pose()

            if not self.monitor(
                name,
                self.checker,
                allow_target_contact=True
            ):
                return self.stop("Gripper collision")

        if not self.retained(name):
            return self.stop("Both jaw contacts not established")

        print("Both jaw contacts established.")

        actual_gripper = float(
            self.robot.sim.get_state()["arm_position"][5]
        )

        print("\n===== LIFTING =====")

        lift = self.motion.plan_cartesian_path(
            self.robot.joint_angles(),
            candidate["q_lift"],
            gripper=actual_gripper,
            target=name,
            allow_target_contact=True
        )

        if lift is None:
            return self.stop("No screened lift path")

        if not self.execute_checked(
            lift,
            0,
            name,
            allow_target_contact=True,
            carried=self.carried,
            settle_time=2.0
        ):
            return self.stop("Collision during lift")

        final = self.robot.object_state(
            name
        )["position"]

        lifted = final[2] - initial[2]

        print("Object lift height (mm):", lifted * 1000)
        print("Object retained:", self.retained(name))

        if lifted < 0.05 or not self.retained(name):
            return self.stop("Lift verification failed")

        return True

    def verify_delivery(self, name, carried):

        linear_velocity = np.zeros(3)
        angular_velocity = np.zeros(3)
        stable_steps = 0
        required_stable_steps = max(
            1,
            int(np.ceil(0.2 / self.robot.control_dt))
        )
        maximum_wait_steps = max(
            required_stable_steps,
            int(np.ceil(5.0 / self.robot.control_dt))
        )

        for _ in range(maximum_wait_steps):
            velocity = self.robot.data.qvel[
                carried.dof_address:
                carried.dof_address + 6
            ]
            linear_velocity = velocity[:3].copy()
            angular_velocity = velocity[3:].copy()

            if (
                np.linalg.norm(linear_velocity) < 0.01
                and np.linalg.norm(angular_velocity) < 0.1
            ):
                stable_steps += 1
                if stable_steps >= required_stable_steps:
                    break
            else:
                stable_steps = 0

            self.robot.step()

        tray = self.environment["tray"]

        center = np.asarray(
            tray["center_world"]
        )

        limits = np.array([
            tray["length"] / 2,
            tray["width"] / 2
        ])

        limits -= tray["wall_thickness"]

        object_position = self.robot.object_state(
            name
        )["position"]

        inside = np.all(
            np.abs(object_position[:2] - center)
            <= limits
        )

        corners = carried.actual_corners()

        tray_bottom = (
            self.environment["simulation"]["support_z_world"]
            + tray["bottom_thickness"]
        )

        bottom = np.min(corners[:, 2])

        supported = abs(bottom - tray_bottom) < 0.005

        stationary = (
            stable_steps >= required_stable_steps
        )

        contacts = self.target_contacts(name)

        jaw_free = not any(
            c["geometry"] in (
                "Wrist_Roll_08c-v1_pad",
                "Moving_Jaw_08d-v1_pad"
            )
            and c["normal_force"] > 0.01
            for c in contacts
        )

        supported_by_tray = any(
            c["geometry"] == "tray_bottom"
            and c["normal_force"] > 0.01
            for c in contacts
        )

        print("\n===== DELIVERY VERIFICATION =====")
        print("Object inside tray:", bool(inside))
        print(
            "Tray edge margin (mm):",
            (
                limits
                - np.max(np.abs(corners[:, :2] - center), axis=0)
            ).round(2)
        )
        print(
            "Bounding-box bottom estimate:",
            bool(supported)
        )
        print(
            "Contact with tray bottom:",
            bool(supported_by_tray)
        )
        print(
            "Bottom clearance error (mm):",
            float((bottom - tray_bottom) * 1000)
        )
        print("Object stationary:", bool(stationary))
        print(
            "Object speed (m/s, rad/s):",
            round(float(np.linalg.norm(linear_velocity)), 5),
            round(float(np.linalg.norm(angular_velocity)), 5)
        )
        print("Object released:", jaw_free)
        print("Object contacts:", contacts)

        passed = bool(
            inside
            and supported_by_tray
            and jaw_free
        )
        if not passed:
            failed_checks = [
                label
                for label, valid in (
                    ("inside tray", inside),
                    ("supported by tray bottom", supported_by_tray),
                    ("released from gripper", jaw_free)
                )
                if not valid
            ]
            print(
                "Placement verification failed checks:",
                ", ".join(failed_checks)
            )

        return passed

    def checked_cached_delivery(
        self,
        name,
        delivery,
        cached_plan
    ):
        try:
            transport = np.asarray(
                cached_plan["transport"]["position"],
                dtype=float
            )
            lower = np.asarray(
                cached_plan["lower"]["position"],
                dtype=float
            )
            q_above = np.asarray(
                cached_plan["q_above"],
                dtype=float
            )
            q_release = np.asarray(
                cached_plan["q_release"],
                dtype=float
            )
        except (KeyError, TypeError, ValueError):
            return None

        if (
            transport.ndim != 2
            or lower.ndim != 2
            or transport.shape[1:] != (5,)
            or lower.shape[1:] != (5,)
            or len(transport) < 2
            or len(lower) < 2
            or q_above.shape != (5,)
            or q_release.shape != (5,)
            or not all(np.all(np.isfinite(value)) for value in (
                transport,
                lower,
                q_above,
                q_release
            ))
        ):
            return None

        q_current = self.robot.joint_angles()
        tolerance = np.radians(2.0)
        if (
            np.max(np.abs(transport[0] - q_current))
            > tolerance
            or np.max(np.abs(transport[-1] - q_above)) > 1e-3
            or np.max(np.abs(lower[0] - q_above)) > 1e-3
            or np.max(np.abs(lower[-1] - q_release)) > 1e-3
        ):
            return None

        checked_transport = np.vstack((q_current, transport))
        for positions in (checked_transport, lower):
            if not delivery.checker.trajectory_safe(
                {"position": positions},
                gripper=delivery.gripper,
                target=name,
                allow_target_contact=True
            ):
                return None

        return {
            "transport": {"position": transport},
            "lower": {"position": lower},
            "q_above": q_above,
            "q_release": q_release
        }

    def retract(self, name):

        q_start = self.robot.joint_angles()

        T = grasp_transform(q_start)

        position = T[:3, 3]
        rotation = T[:3, :3]

        direction = rotation[:, 2]
        jaw_axis = rotation[:, 0]

        for distance in [0.07, 0.05, 0.03]:

            targets = [
                position - distance * direction,
                position + np.array([0, 0, distance])
            ]

            for target in targets:

                result = inverse_kinematics(
                    target,
                    q_initial=q_start,
                    direction=direction,
                    jaw_axis=jaw_axis,
                    tolerance=0.0015,
                    attempts=4
                )

                if not result["success"]:
                    continue

                q_end = result["q"]

                trajectory = self.motion.plan_cartesian_path(
                    q_start,
                    q_end,
                    gripper=100,
                    target=name,
                    allow_target_contact=True
                )

                if trajectory is not None:

                    return self.execute_checked(
                        trajectory,
                        100,
                        name,
                        allow_target_contact=True,
                        settle_time=1.0
                    )

        return False

    def retreat_from_tray(self, name, lower_trajectory):
        start = self.robot.joint_angles()
        positions = np.asarray(
            lower_trajectory["position"],
            dtype=float
        )[::-1]

        if positions.ndim != 2 or positions.shape[1:] != (5,):
            return False

        positions = np.vstack((start, positions))
        trajectory = {"position": positions}

        if not self.checker.trajectory_safe(
            trajectory,
            gripper=100,
            target=name,
            allow_target_contact=True
        ):
            return False

        return self.execute_checked(
            trajectory,
            100,
            name,
            allow_target_contact=True,
            settle_time=0.5
        )

    def execute(self, name, object_config):

        self.holding = False
        self.released = False

        if not self.grasp_and_lift(name, object_config):
            return False

        print("\n===== CAPTURING CARRIED OBJECT =====")

        carried = self.carried
        if carried is None:
            return self.stop("Grasp attachment was not initialized")

        print(
            "Relative object position:",
            carried.relative_position
        )

        delivery = DeliveryPlanner(
            self.robot,
            carried,
            self.grasp_planner.surface_z
        )
        if name in {"sunflower", "dino"}:
            delivery.motion.duration = max(
                delivery.motion.duration,
                float(object_config.get("transport_duration", 4.0))
            )

        print("\n===== PLANNING DELIVERY =====")

        cached_delivery = (
            self.preferred_plan.get("delivery")
            if isinstance(self.preferred_plan, dict)
            else None
        )
        plan = (
            self.checked_cached_delivery(
                name,
                delivery,
                cached_delivery
            )
            if cached_delivery is not None
            else None
        )

        if plan is not None:
            print("Using saved delivery trajectories after collision checks.")
        else:
            plan = delivery.plan()

        if plan is None:

            print(
                "Last collision:",
                delivery.checker.last_collision
            )

            return self.stop("No safe delivery plan")

        self.selected_delivery = {
            "transport": {
                "position": np.asarray(
                    plan["transport"]["position"]
                ).copy()
            },
            "lower": {
                "position": np.asarray(
                    plan["lower"]["position"]
                ).copy()
            },
            "q_above": np.asarray(plan["q_above"]).copy(),
            "q_release": np.asarray(plan["q_release"]).copy()
        }

        print("\n===== TRANSPORTING OBJECT =====")

        if not self.execute_checked(
            plan["transport"],
            0,
            name,
            checker=delivery.checker,
            allow_target_contact=True,
            carried=carried,
            settle_time=1.0
        ):
            return self.stop("Transport failed")

        error = self.position_error(
            plan["q_above"]
        )

        print("Transport error (mm):", error * 1000)

        if error > 0.005:
            return self.stop("Transport tracking error")

        print("\n===== LOWERING OBJECT =====")

        if not self.execute_checked(
            plan["lower"],
            0,
            name,
            checker=delivery.checker,
            allow_target_contact=True,
            carried=carried,
            settle_time=1.0
        ):
            return self.stop("Lowering failed")

        error = self.position_error(
            plan["q_release"]
        )

        print("Release pose error (mm):", error * 1000)

        if error > 0.005:
            return self.stop("Release pose tracking error")

        corners = carried.actual_corners()

        if not delivery.inside_tray(corners):
            return self.stop("Object not aligned with tray")

        tray_bottom = (
            self.environment["simulation"]["support_z_world"]
            + self.environment["tray"]["bottom_thickness"]
        )

        gap = np.min(corners[:, 2]) - tray_bottom

        print("Actual release gap (mm):", gap * 1000)

        if not 0.005 <= gap <= 0.055:
            return self.stop("Unsafe release height")

        print("\n===== RELEASING OBJECT =====")

        q_release = self.robot.joint_angles()

        actual_gripper = float(
            self.robot.sim.get_state()["arm_position"][5]
        )

        if not self.checker.gripper_motion_safe(
            q_release,
            start_percent=actual_gripper,
            end_percent=100,
            target=name
        ):
            return self.stop("Unsafe gripper opening")

        for percent in np.linspace(
            actual_gripper, 100, 101
        ):

            self.robot.command(q_release, percent)
            self.robot.step()
            carried.synchronize_live_pose()

            if not self.monitor(
                name,
                self.checker,
                allow_target_contact=True
            ):
                return self.stop("Collision during release")

        self.holding = False
        self.released = True
        carried.release()

        self.robot.settle(2.0)

        placement_verified = self.verify_delivery(name, carried)
        if not placement_verified:
            return self.stop("Placement verification failed")

        print("\n===== RETRACTING GRIPPER =====")

        if not self.retract(name):
            print(
                "Standard retract unavailable; trying the checked reverse-lowering path."
            )
            if not self.retreat_from_tray(
                name,
                plan["lower"]
            ):
                print(
                    "WARNING: object placement succeeded, but the arm could not retract."
                )

        print("\n===== RETURNING HOME =====")

        home = self.motion.plan_joint_path(
            self.robot.joint_angles(),
            self.home,
            gripper=100,
            target=name
        )

        if home is None:
            print(
                "WARNING: no safe home path; continuing from the current arm pose."
            )
            home_error = float("inf")
        else:
            returned_home = self.execute_checked(
                home,
                100,
                name,
                settle_time=2.0
            )
            home_error = np.max(np.abs(
                np.degrees(
                    self.robot.joint_angles() - self.home
                )
            ))

            if not returned_home or home_error >= 2.0:
                print(
                    "WARNING: placement succeeded, but the arm did not return home."
                )

        print(
            "\nPICK AND PLACE:",
            "PASSED" if placement_verified else "FAILED"
        )

        return placement_verified