import numpy as np
import mujoco


class GravityCompensation:

    def __init__(self, robot):

        self.robot = robot
        self.model = robot.model
        self.data = robot.data

        self.gravity_data = mujoco.MjData(
            self.model
        )

        self.enabled = True
        self.scale = 1.0

        self.actuator_ids = np.asarray(
            robot.sim._arm_ctrl[:5],
            dtype=int
        )

        self.joint_ids = np.asarray(
            self.model.actuator_trnid[
                self.actuator_ids, 0
            ],
            dtype=int
        )

        self.dof_ids = np.asarray(
            self.model.jnt_dofadr[
                self.joint_ids
            ],
            dtype=int
        )

        self.max_torque = np.full(
            5, 3.0
        )

        self.last_torque = np.zeros(5)

    def compute(self):

        self.gravity_data.qpos[:] = (
            self.data.qpos
        )

        self.gravity_data.qvel[:] = 0.0
        self.gravity_data.qacc[:] = 0.0

        mujoco.mj_forward(
            self.model,
            self.gravity_data
        )

        gravity = (
            self.gravity_data.qfrc_bias[
                self.dof_ids
            ].copy()
        )

        torque = self.scale * gravity

        torque = np.clip(
            torque,
            -self.max_torque,
            self.max_torque
        )

        return torque

    def apply(self):

        if not self.enabled:

            self.clear()

            return np.zeros(5)

        torque = self.compute()

        self.data.qfrc_applied[
            self.dof_ids
        ] = torque

        self.last_torque = torque.copy()

        return torque

    def clear(self):

        self.data.qfrc_applied[
            self.dof_ids
        ] = 0.0

        self.last_torque[:] = 0.0

    def set_enabled(self, enabled):

        self.enabled = bool(enabled)

        if not self.enabled:
            self.clear()