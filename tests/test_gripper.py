import unittest

from control.gripper import Gripper


class TestGripper(unittest.TestCase):
    def test_commands(self):
        gripper = Gripper()

        self.assertEqual(gripper.open(), 100)
        self.assertEqual(gripper.close(), 0)

    def test_objects(self):
        gripper = Gripper()

        widths = [
            0.040,
            0.023,
            0.030,
            0.043
        ]

        for width in widths:
            self.assertTrue(
                gripper.can_grasp(width)
            )

    def test_large_object(self):
        gripper = Gripper()

        self.assertFalse(
            gripper.can_grasp(0.20)
        )


if __name__ == "__main__":
    unittest.main()