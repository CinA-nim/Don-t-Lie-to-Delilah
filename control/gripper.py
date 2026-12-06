import numpy as np

from kinematics.forward_kinematics import PARAMS


class Gripper:
    def __init__(self):
        config = PARAMS["gripper"]

        self.min_width = config["min_width"]
        self.max_width = config["max_width"]
        self.clearance = config["grasp_clearance"]

    def open(self):
        return 100.0

    def close(self):
        return 0.0

    def width_to_percent(self, width):
        width = np.clip(
            width,
            self.min_width,
            self.max_width
        )

        return float(
            100 * (width - self.min_width)
            / (self.max_width - self.min_width)
        )

    def approach_width(self, object_width):
        width = object_width + self.clearance

        if width > self.max_width:
            raise ValueError("Object exceeds gripper opening")

        return width

    def approach_percent(self, object_width):
        return self.width_to_percent(
            self.approach_width(object_width)
        )

    def can_grasp(self, object_width):
        return (
            self.min_width <= object_width
            and object_width + self.clearance
            <= self.max_width
        )