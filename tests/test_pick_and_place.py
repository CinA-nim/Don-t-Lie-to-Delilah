import unittest
import os

from simulation.simulator import DelilahSimulator
from control.pick_and_place import PickAndPlace


@unittest.skipUnless(
    os.environ.get("DELILAH_INTEGRATION_TEST") == "1",
    "Run after kinematic calibration"
)
class TestPickAndPlace(unittest.TestCase):
    def test_delivery(self):
        robot = DelilahSimulator(
            view=False,
            seed=42
        )

        try:
            robot.settle(1.0)

            controller = PickAndPlace(
                robot,
                robot.environment
            )

            success = controller.execute(
                "sunflower",
                robot.objects["sunflower"]
            )

            self.assertTrue(success)

        finally:
            robot.close()


if __name__ == "__main__":
    unittest.main()