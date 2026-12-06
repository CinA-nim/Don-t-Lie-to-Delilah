import numpy as np

from kinematics.inverse_kinematics import (
    inverse_kinematics
)

from .trajectory import generate_trajectory
from .collision_checker import CollisionChecker
from .gripper import Gripper


class PickAndPlace:
    def __init__(self, robot, environment):
        self.robot = robot
        self.environment = environment
        self.motion = environment["motion"]
        self.gripper = Gripper()

        surface = robot.world_to_base(
            [0, 0, environment["simulation"]["support_z_world"]]
        )[2]

        self.checker = CollisionChecker(surface)

    def plan_pose(self, target, q, direction, jaw_axis):
        result = inverse_kinematics(
            target,
            q_initial=q,
            direction=direction,
            jaw_axis=jaw_axis
        )

        if not result["success"]:
            raise RuntimeError(
                f"IK failed at {target}: "
                f"error={result['error']:.4f} m"
            )

        return result["q"]

    def plan(self, name, object_config):
        state = self.robot.object_state(name)

        center = state["position"]
        rotation = state["rotation"]

        height = object_config["dimensions"][2]
        grasp_height = object_config["grasp_height"]

        grasp_world = center + rotation @ np.array([
            0, 0, grasp_height - height / 2
        ])

        target = self.robot.world_to_base(grasp_world)

        if not self.gripper.can_grasp(
            object_config["grasp_width"]
        ):
            raise RuntimeError("Object too wide")

        direction = self.robot.world_vector_to_base(
            rotation[:, 0]
        )

        direction[2] = 0

        if np.linalg.norm(direction) < 1e-6:
            raise RuntimeError("Object orientation invalid")

        direction /= np.linalg.norm(direction)

        if direction @ target < 0:
            direction = -direction

        jaw_axis = np.cross(
            [0, 0, 1], direction
        )

        approach = (
            target
            - self.motion["approach_distance"] * direction
        )

        lift = target + np.array([
            0, 0, self.motion["lift_distance"]
        ])

        tray = self.environment["tray"]

        release_world = np.array([
            *tray["center_world"],
            tray["bottom_thickness"]
            + grasp_height
            + self.motion["release_clearance"]
        ])

        release = self.robot.world_to_base(
            release_world
        )

        above_tray = release + np.array([
            0, 0, self.motion["lift_distance"]
        ])

        retreat = (
            above_tray
            - self.motion["approach_distance"] * direction
        )

        q = self.robot.joint_angles()
        opened = self.gripper.open()
        closed = self.gripper.close()

        waypoints = [
            ("Approach", approach, opened),
            ("Grasp position", target, opened),
            ("Close gripper", target, closed),
            ("Lift", lift, closed),
            ("Above tray", above_tray, closed),
            ("Lower", release, closed),
            ("Release", release, opened),
            ("Retract", retreat, opened)
        ]

        plan = []

        for label, position, gripper in waypoints:
            q_next = self.plan_pose(
                position, q, direction, jaw_axis
            )

            trajectory = generate_trajectory(
                q,
                q_next,
                duration=self.motion["minimum_duration"],
                dt=self.robot.control_dt
            )

            if not self.checker.trajectory_safe(
                trajectory
            ):
                raise RuntimeError(
                    f"Unsafe trajectory: {label}"
                )

            plan.append({
                "label": label,
                "trajectory": trajectory,
                "gripper": gripper
            })

            q = q_next

        return plan

    def execute(self, name, object_config):
        plan = self.plan(name, object_config)

        initial_z = self.robot.object_state(
            name
        )["position"][2]

        self.robot.set_gripper(self.gripper.open())

        for stage in plan:
            label = stage["label"]
            print(label)

            self.robot.execute_trajectory(
                stage["trajectory"],
                stage["gripper"]
            )

            self.robot.settle(
                self.motion["settle_time"]
            )

            if label == "Lift":
                current_z = self.robot.object_state(
                    name
                )["position"][2]

                if current_z - initial_z < 0.03:
                    raise RuntimeError(
                        "Grasp failed: object was not lifted"
                    )

        return self.robot.object_in_tray(
            name,
            self.environment["tray"]
        )