import unittest
import numpy as np

from control.trajectory import generate_trajectory


class TestTrajectory(unittest.TestCase):
    def test_endpoints(self):
        start = np.zeros(5)
        end = np.radians([30, 40, -50, 60, 90])

        result = generate_trajectory(
            start, end
        )

        np.testing.assert_allclose(
            result["position"][0],
            start
        )

        np.testing.assert_allclose(
            result["position"][-1],
            end
        )

        np.testing.assert_allclose(
            result["velocity"][0],
            np.zeros(5),
            atol=1e-8
        )

        np.testing.assert_allclose(
            result["velocity"][-1],
            np.zeros(5),
            atol=1e-8
        )

        self.assertLessEqual(
            np.max(
                np.abs(result["velocity"])
            ),
            np.radians(45) + 1e-8
        )


if __name__ == "__main__":
    unittest.main()