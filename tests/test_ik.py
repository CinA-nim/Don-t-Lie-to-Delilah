import unittest
import numpy as np

from kinematics.forward_kinematics import (
    grasp_position,
    within_joint_limits
)

from kinematics.inverse_kinematics import (
    inverse_kinematics
)


class TestIK(unittest.TestCase):
    def test_reachable_target(self):
        q = np.radians([20, 30, -40, 50, 60])

        target = grasp_position(q)

        result = inverse_kinematics(target)

        self.assertTrue(result["success"])
        self.assertLess(result["error"], 0.003)

        self.assertTrue(
            within_joint_limits(result["q"])
        )

    def test_unreachable_target(self):
        result = inverse_kinematics(
            [2.0, 2.0, 2.0]
        )

        self.assertFalse(result["success"])


if __name__ == "__main__":
    unittest.main()