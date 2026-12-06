import unittest
import numpy as np

from kinematics.jacobian import (
    position_jacobian,
    numerical_jacobian
)


class TestJacobian(unittest.TestCase):
    def test_numerical_comparison(self):
        configurations = [
            np.zeros(5),
            np.radians([20, 30, -40, 50, 60]),
            np.radians([-30, 20, 40, -20, 90])
        ]

        for q in configurations:
            for tool in ["grasp", "fingertip"]:
                analytical = position_jacobian(
                    q, tool
                )

                numerical = numerical_jacobian(
                    q, tool
                )

                np.testing.assert_allclose(
                    analytical,
                    numerical,
                    atol=1e-6
                )


if __name__ == "__main__":
    unittest.main()