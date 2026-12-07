import numpy as np
import mujoco

from .collision_checker import CollisionChecker


class CarriedObject:

    def __init__(self, robot, name):

        self.robot = robot
        self.model = robot.model
        self.name = name

        self.body_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            name
        )

        self.jaw_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "Wrist_Roll_08c-v1"
        )

        if self.body_id < 0 or self.jaw_id < 0:
            raise RuntimeError("Invalid object or jaw body")

        joint_id = int(
            self.model.body_jntadr[self.body_id]
        )

        if joint_id < 0:
            raise RuntimeError("Object has no free joint")

        if self.model.jnt_type[joint_id] != (
            mujoco.mjtJoint.mjJNT_FREE
        ):
            raise RuntimeError("Object joint is not free")

        self.qpos_address = int(
            self.model.jnt_qposadr[joint_id]
        )

        self.dof_address = int(
            self.model.jnt_dofadr[joint_id]
        )

        self.dimensions = np.asarray(
            robot.objects[name]["dimensions"],
            dtype=float
        )

        self.attached = True
        self.capture()

    def body_pose(self, data, body_id):

        position = data.xpos[body_id].copy()

        rotation = data.xmat[
            body_id
        ].reshape(3, 3).copy()

        return position, rotation

    def capture(self):

        data = self.robot.data

        pg, Rg = self.body_pose(
            data, self.jaw_id
        )

        po, Ro = self.body_pose(
            data, self.body_id
        )

        self.relative_position = Rg.T @ (po - pg)
        self.relative_rotation = Rg.T @ Ro

    def predicted_pose(self, data):

        pg, Rg = self.body_pose(
            data, self.jaw_id
        )

        position = (
            pg + Rg @ self.relative_position
        )

        rotation = (
            Rg @ self.relative_rotation
        )

        return position, rotation

    def synchronize_live_pose(self):

        if not self.attached:
            return

        data = self.robot.data
        position, rotation = self.predicted_pose(data)

        quaternion = np.zeros(4)

        mujoco.mju_mat2Quat(
            quaternion,
            rotation.flatten()
        )

        address = self.qpos_address
        data.qpos[address:address + 3] = position
        data.qpos[address + 3:address + 7] = quaternion
        data.qvel[
            self.dof_address:self.dof_address + 6
        ] = 0

        mujoco.mj_forward(
            self.model, data
        )

    def release(self):

        self.attached = False

    def apply_to_planning_data(self, data):

        if data is self.robot.data:
            raise RuntimeError(
                "Cannot reposition live simulation object"
            )

        position, rotation = self.predicted_pose(data)

        quaternion = np.zeros(4)

        mujoco.mju_mat2Quat(
            quaternion,
            rotation.flatten()
        )

        address = self.qpos_address

        data.qpos[address:address + 3] = position

        data.qpos[
            address + 3:address + 7
        ] = quaternion

        data.qvel[
            self.dof_address:self.dof_address + 6
        ] = 0

        mujoco.mj_forward(
            self.model, data
        )

    def corners(self, position, rotation):

        half = self.dimensions / 2

        local = np.array([
            [x, y, z]
            for x in [-half[0], half[0]]
            for y in [-half[1], half[1]]
            for z in [-half[2], half[2]]
        ])

        return local @ rotation.T + position

    def actual_corners(self):

        position, rotation = self.body_pose(
            self.robot.data,
            self.body_id
        )

        return self.corners(position, rotation)

    def slip_error(self):

        predicted, _ = self.predicted_pose(
            self.robot.data
        )

        actual = self.robot.data.xpos[
            self.body_id
        ]

        return float(
            np.linalg.norm(actual - predicted)
        )


class CarriedObjectCollisionChecker(CollisionChecker):

    def __init__(self, robot, carried, support_z):

        super().__init__(
            support_z=support_z,
            robot=robot
        )

        self.carried = carried

    def set_configuration(self, q, gripper):

        super().set_configuration(q, gripper)

        self.carried.apply_to_planning_data(
            self.data
        )

    def detect_collisions(
        self,
        target=None,
        allow_target_contact=False
    ):

        collisions = super().detect_collisions(
            target=self.carried.name,
            allow_target_contact=True
        )

        target_id = self.carried.body_id

        for i in range(self.data.ncon):

            contact = self.data.contact[i]

            if contact.dist >= -self.contact_tolerance:
                continue

            g1 = int(contact.geom1)
            g2 = int(contact.geom2)

            if g1 < 0 or g2 < 0:
                continue

            b1 = int(self.model.geom_bodyid[g1])
            b2 = int(self.model.geom_bodyid[g2])

            if target_id not in (b1, b2):
                continue

            other_body = b2 if b1 == target_id else b1

            if other_body in self.robot_bodies:
                continue

            collisions.append({
                "geom1": self.geom_name(g1),
                "geom2": self.geom_name(g2),
                "penetration": -float(contact.dist),
                "reason": "Carried object collision"
            })

        return collisions