import copy
import numpy as np

from control.adaptive_grasp import AdaptiveGraspPlanner


class ObjectGraspPlanner(AdaptiveGraspPlanner):

    def height_offsets(self, name):

        if name == "dino":
            return [
                0.0,
                0.010,
                0.020,
                -0.005
            ]

        if name == "sunflower":
            return [
                0.0,
                0.010,
                -0.010,
                0.020,
                -0.020
            ]

        return super().height_offsets(name)

    def pitch_options(self, name):

        if name == "dino":
            return [
                0,
                -15,
                -30,
                -45,
                -60,
                -75
            ]

        if name == "sunflower":
            return [
                -15,
                0,
                -30,
                -45,
                -60,
                -75,
                -90
            ]

        return super().pitch_options(name)

    def yaw_options(self, name):

        if name in ["dino", "sunflower"]:
            return [
                0,
                -30,
                30,
                -60,
                60,
                -15,
                15,
                -45,
                45,
                -90,
                90
            ]

        return super().yaw_options(name)

    def object_radius(self, name, axis):

        if name != "dino":
            return super().object_radius(name, axis)

        state = self.robot.object_state(name)

        axis = np.array(
            axis,
            dtype=float,
            copy=True
        )

        axis /= np.linalg.norm(axis)

        axis_world = (
            self.robot.base_to_world(axis)
            - self.robot.base_to_world([0, 0, 0])
        )

        local_axis = (
            state["rotation"].T @ axis_world
        )

        torso_radii = np.array([
            0.023,
            0.019,
            0.036
        ])

        return float(
            np.linalg.norm(
                torso_radii * local_axis
            )
        )

    def generate_candidates(self, name, config):

        config = copy.deepcopy(config)

        if name == "dino":

            config["grasp_height"] = 0.046

            print(
                "Using dinosaur torso geometry"
            )

            print(
                "Nominal grasp height: 46 mm"
            )

        return super().generate_candidates(
            name,
            config
        )