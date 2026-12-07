import copy
import numpy as np

from control.adaptive_grasp import AdaptiveGraspPlanner


class ObjectGraspPlanner(AdaptiveGraspPlanner):

    def height_offsets(self, name):

        if name == "dino":
            return [
                0.0,
                -0.005,
                0.005
            ]

        if name == "sunflower":
            return [
                0.0,
                -0.005,
                0.005
            ]

        return super().height_offsets(name)

    def pitch_options(self, name):

        if name == "dino":
            return [-90]

        if name == "sunflower":
            return [-90]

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

        if name == "sunflower":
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
                self.robot.object_state(name)["rotation"].T
                @ axis_world
            )

            head_radii = np.array([
                0.039,
                0.018,
                0.045
            ])

            return float(
                np.linalg.norm(head_radii * local_axis)
            )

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

        head_radii = np.array([
            0.025,
            0.018,
            0.026
        ])

        return float(
            np.linalg.norm(
                head_radii * local_axis
            )
        )

    def generate_candidates(self, name, config):

        config = copy.deepcopy(config)

        if name == "sunflower":
            print(
                "Using top-down sunflower head grasp"
            )

        if name == "dino":
            print(
                "Using top-down dinosaur head grasp"
            )

        return super().generate_candidates(
            name,
            config
        )