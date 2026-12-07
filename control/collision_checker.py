import numpy as np
import mujoco

from lekiwi_sim.simulator import (
    MODEL_BASE_BODY,
    MODEL_FIXED_JAW_BODY,
    MODEL_MOVING_JAW_BODY
)

from kinematics.forward_kinematics import (
    joint_positions,
    grasp_position,
    fingertip_position,
    within_joint_limits
)


class CollisionChecker:

    def __init__(
        self,
        support_z=-0.035,
        robot=None
    ):

        self.support_z = support_z
        self.robot = robot

        self.minimum_clearance = 0.002
        self.contact_tolerance = 0.0001

        self.last_collision = None

        if robot is not None:

            self.model = robot.model
            self.data = mujoco.MjData(self.model)

            self.base_id = self.body_id(
                MODEL_BASE_BODY
            )

            self.fixed_jaw_id = self.body_id(
                MODEL_FIXED_JAW_BODY
            )

            self.moving_jaw_id = self.body_id(
                MODEL_MOVING_JAW_BODY
            )

            self.robot_bodies = {
                i for i in range(self.model.nbody)
                if self.is_descendant(
                    i, self.base_id
                )
            }

            self.object_bodies = {
                name: self.body_id(name)
                for name in robot.objects
            }

    def body_id(self, name):

        body = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            name
        )

        if body < 0:
            raise ValueError(
                f"Unknown body: {name}"
            )

        return body

    def geom_name(self, geom):

        name = mujoco.mj_id2name(
            self.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            geom
        )

        return name or f"geom_{geom}"

    def is_descendant(self, body, parent):

        while body > 0:

            if body == parent:
                return True

            body = self.model.body_parentid[body]

        return body == parent

    def sync_state(self):

        self.data.qpos[:] = (
            self.robot.data.qpos
        )

        self.data.qvel[:] = 0

        self.data.ctrl[:] = (
            self.robot.data.ctrl
        )

        mujoco.mj_forward(
            self.model,
            self.data
        )

    def geometric_check(self, q):

        q = np.asarray(q, dtype=float)

        if q.shape != (5,):
            return False

        if not np.all(np.isfinite(q)):
            return False

        if not within_joint_limits(q):
            return False

        points = joint_positions(q)

        if not np.all(np.isfinite(points)):
            return False

        if np.any(
            points[1:, 2] < self.support_z
        ):
            return False

        if (
            grasp_position(q)[2]
            < self.support_z
            + self.minimum_clearance
        ):
            return False

        if (
            fingertip_position(q)[2]
            < self.support_z
            + self.minimum_clearance
        ):
            return False

        return True

    def set_configuration(self, q, gripper):

        arm = np.append(
            np.degrees(q),
            np.clip(gripper, 0, 100)
        )

        self.data.qpos[
            self.robot.sim._arm_qpos
        ] = self.robot.sim._arm_to_model(arm)

        self.data.qvel[:] = 0

        mujoco.mj_forward(
            self.model,
            self.data
        )

    def is_jaw(self, body):

        return body in {
            self.fixed_jaw_id,
            self.moving_jaw_id
        }

    def is_expected_floor_contact(
        self,
        geom1,
        geom2
    ):

        if not self.robot.environment[
            "simulation"
        ]["fixed_base"]:
            return False

        for floor_geom, roller_geom in [
            (geom1, geom2),
            (geom2, geom1)
        ]:

            if self.geom_name(floor_geom) != "floor":
                continue

            body = int(
                self.model.geom_bodyid[roller_geom]
            )

            if body not in self.robot_bodies:
                continue

            body_name = mujoco.mj_id2name(
                self.model,
                mujoco.mjtObj.mjOBJ_BODY,
                body
            ) or ""

            parent = int(
                self.model.body_parentid[body]
            )

            parent_name = mujoco.mj_id2name(
                self.model,
                mujoco.mjtObj.mjOBJ_BODY,
                parent
            ) or ""

            if (
                body_name.startswith("roller_")
                and parent_name.startswith(
                    "4-Omni-Directional-Wheel"
                )
            ):
                return True

        return False

    def detect_collisions(
        self,
        target=None,
        allow_target_contact=False
    ):

        collisions = []

        target_id = self.object_bodies.get(
            target, -1
        )

        for i in range(self.data.ncon):

            contact = self.data.contact[i]

            if (
                contact.dist
                >= -self.contact_tolerance
            ):
                continue

            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)

            if geom1 < 0 or geom2 < 0:
                continue

            if self.is_expected_floor_contact(
                geom1, geom2
            ):
                continue

            body1 = int(
                self.model.geom_bodyid[geom1]
            )

            body2 = int(
                self.model.geom_bodyid[geom2]
            )

            robot1 = body1 in self.robot_bodies
            robot2 = body2 in self.robot_bodies

            if not robot1 and not robot2:
                continue

            if robot1 and robot2:

                collisions.append({
                    "geom1": self.geom_name(geom1),
                    "geom2": self.geom_name(geom2),
                    "penetration": -float(
                        contact.dist
                    )
                })

                continue

            if robot1:
                robot_body = body1
                robot_geom = geom1
                other_body = body2

            else:
                robot_body = body2
                robot_geom = geom2
                other_body = body1

            robot_geom_name = self.geom_name(
                robot_geom
            )

            if (
                allow_target_contact
                and other_body == target_id
                and self.is_jaw(robot_body)
                and robot_geom_name.endswith("_pad")
            ):
                continue

            collisions.append({
                "geom1": self.geom_name(geom1),
                "geom2": self.geom_name(geom2),
                "penetration": -float(
                    contact.dist
                )
            })

        return collisions

    def configuration_safe(
        self,
        q,
        gripper=100.0,
        target=None,
        allow_target_contact=False,
        sync=True
    ):

        self.last_collision = None

        if not self.geometric_check(q):

            self.last_collision = {
                "reason": "Joint limit or surface clearance"
            }

            return False

        if self.robot is None:
            return True

        if sync:
            self.sync_state()

        self.set_configuration(
            q, gripper
        )

        collisions = self.detect_collisions(
            target=target,
            allow_target_contact=allow_target_contact
        )

        if collisions:

            self.last_collision = {
                "reason": "MuJoCo geometry collision",
                "contacts": collisions
            }

            return False

        return True

    def trajectory_safe(
        self,
        trajectory,
        gripper=100.0,
        target=None,
        allow_target_contact=False,
        max_step_deg=1.0
    ):

        positions = np.asarray(
            trajectory["position"],
            dtype=float
        )

        if len(positions) == 0:
            return False

        if self.robot is not None:
            self.sync_state()

        samples = [positions[0]]

        for start, end in zip(
            positions[:-1],
            positions[1:]
        ):

            difference = np.max(
                np.abs(
                    np.degrees(end - start)
                )
            )

            count = max(
                1,
                int(np.ceil(
                    difference / max_step_deg
                ))
            )

            for i in range(1, count + 1):

                samples.append(
                    start
                    + (end - start) * i / count
                )

        for index, q in enumerate(samples):

            if not self.configuration_safe(
                q,
                gripper=gripper,
                target=target,
                allow_target_contact=allow_target_contact,
                sync=False
            ):

                self.last_collision["sample"] = index

                self.last_collision["q_deg"] = (
                    np.degrees(q).tolist()
                )

                return False

        return True

    def gripper_motion_safe(
        self,
        q,
        start_percent,
        end_percent,
        target=None
    ):

        if self.robot is not None:
            self.sync_state()

        count = max(
            2,
            int(
                abs(end_percent - start_percent)
                / 2
            ) + 1
        )

        for percent in np.linspace(
            start_percent,
            end_percent,
            count
        ):

            if not self.configuration_safe(
                q,
                gripper=percent,
                target=target,
                allow_target_contact=True,
                sync=False
            ):

                self.last_collision[
                    "gripper_percent"
                ] = float(percent)

                return False

        return True