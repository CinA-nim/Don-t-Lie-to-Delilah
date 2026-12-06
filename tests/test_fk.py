import unittest
import numpy as np

from kinematics.forward_kinematics import (
    forward_kinematics,
    HOME_FINGERTIP,
    fingertip_position,
    grasp_position
)


class TestFK(unittest.TestCase):
    def test_home(self):
        T = forward_kinematics(np.zeros(5))

        np.testing.assert_allclose(
            T[:3, 3],
            HOME_FINGERTIP,
            atol=1e-8
        )

    def test_rotation(self):
        q = np.radians([20, 30, -40, 50, 60])

        R = forward_kinematics(q)[:3, :3]

        np.testing.assert_allclose(
            R.T @ R,
            np.eye(3),
            atol=1e-8
        )

        self.assertAlmostEqual(
            np.linalg.det(R),
            1.0,
            places=8
        )

    def test_simulator(self):
        from lekiwi_sim import LeKiwiSim

        sim = LeKiwiSim(scene="empty")

        try:
            configurations = [
                [0, 0, 0, 0, 0],
                [20, 30, -40, 50, 60],
                [-30, 40, -20, 70, -30]
            ]

            for angles in configurations:
                q = np.radians(angles)

                command = np.append(angles, 100)

                sim.data.qpos[sim._arm_qpos] = (
                    sim._arm_to_model(command)
                )

                import mujoco

                mujoco.mj_forward(
                    sim.model, sim.data
                )

                state = sim.get_state()

                np.testing.assert_allclose(
                    fingertip_position(q),
                    state["fingertip_in_base"],
                    atol=0.003
                )

                np.testing.assert_allclose(
                    grasp_position(q),
                    sim.world_to_base(
                        state["gripper_position"]
                    ),
                    atol=0.003
                )

        finally:
            sim.close()


if __name__ == "__main__":
    unittest.main()