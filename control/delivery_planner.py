import numpy as np

from kinematics.forward_kinematics import (
    grasp_transform
)

from kinematics.inverse_kinematics import (
    inverse_kinematics
)

from .motion_planner import MotionPlanner

from .carried_object import (
    CarriedObjectCollisionChecker
)


class DeliveryPlanner:

    def __init__(self, robot, carried, support_z):

        self.robot = robot
        self.carried = carried

        self.tray = robot.environment["tray"]
        self.motion_config = robot.environment["motion"]

        self.checker = CarriedObjectCollisionChecker(
            robot,
            carried,
            support_z
        )

        self.motion = MotionPlanner(
            robot,
            self.checker
        )

        self.gripper = float(
            robot.sim.get_state()["arm_position"][5]
        )

    def rotation_z(self, angle):

        c = np.cos(angle)
        s = np.sin(angle)

        return np.array([
            [c, -s, 0],
            [s, c, 0],
            [0, 0, 1]
        ])

    def object_pose(self, q):

        self.checker.sync_state()

        self.checker.set_configuration(
            q,
            self.gripper
        )

        return self.carried.predicted_pose(
            self.checker.data
        )

    def inside_tray(self, corners, margin=0.005):

        center = np.asarray(
            self.tray["center_world"]
        )

        limits = np.array([
            self.tray["length"] / 2,
            self.tray["width"] / 2
        ])

        limits -= (
            self.tray["wall_thickness"] + margin
        )

        return bool(np.all(
            np.abs(corners[:, :2] - center)
            <= limits
        ))

    def solve_object_pose(
        self,
        center_world,
        bottom_height,
        rotation,
        q_initial
    ):

        q = q_initial.copy()

        target = self.robot.world_to_base(
            center_world
        )

        for _ in range(6):

            result = inverse_kinematics(
                target,
                q_initial=q,
                direction=rotation[:, 2],
                jaw_axis=rotation[:, 0],
                tolerance=0.0015,
                attempts=4,
                max_iterations=250
            )

            if not result["success"]:
                return None

            q = result["q"]

            position, object_rotation = (
                self.object_pose(q)
            )

            corners = self.carried.corners(
                position,
                object_rotation
            )

            correction = np.array([
                center_world[0] - position[0],
                center_world[1] - position[1],
                bottom_height - np.min(corners[:, 2])
            ])

            if np.linalg.norm(correction) < 0.002:

                if not self.inside_tray(corners):
                    return None

                if not self.checker.configuration_safe(
                    q,
                    gripper=self.gripper,
                    target=self.carried.name
                ):
                    return None

                return q

            target += self.robot.world_vector_to_base(
                correction
            )

        return None

    def plan(self):

        q_start = self.robot.joint_angles()

        T = grasp_transform(q_start)

        current_rotation = T[:3, :3]
        current_position = T[:3, 3]

        tray_x, tray_y = self.tray["center_world"]

        support = self.robot.environment[
            "simulation"
        ]["support_z_world"]

        tray_bottom = (
            support + self.tray["bottom_thickness"]
        )

        current_yaw = np.arctan2(
            current_position[1],
            current_position[0]
        )

        release_clearance = self.motion_config[
            "release_clearance"
        ]

        half_height = self.carried.dimensions[2] / 2

        offsets = [
            [0, 0],
            [-0.025, 0],
            [0.025, 0],
            [0, -0.025],
            [0, 0.025],
            [-0.04, -0.025]
        ]

        for dx, dy in offsets:

            center = np.array([
                tray_x + dx,
                tray_y + dy,
                tray_bottom
                + release_clearance
                + half_height
            ])

            center_base = self.robot.world_to_base(
                center
            )

            tray_yaw = np.arctan2(
                center_base[1],
                center_base[0]
            )

            for yaw_offset in [0, -10, 10, -20, 20]:

                angle = (
                    tray_yaw - current_yaw
                    + np.radians(yaw_offset)
                )

                rotation = (
                    self.rotation_z(angle)
                    @ current_rotation
                )

                for clearance in [
                    release_clearance,
                    0.035,
                    0.045
                ]:

                    q_release = self.solve_object_pose(
                        center,
                        tray_bottom + clearance,
                        rotation,
                        q_start
                    )

                    if q_release is None:
                        continue

                    for lift in [0.08, 0.06, 0.04]:

                        above_center = center.copy()
                        above_center[2] += lift

                        q_above = self.solve_object_pose(
                            above_center,
                            tray_bottom + clearance + lift,
                            rotation,
                            q_release
                        )

                        if q_above is None:
                            continue

                        lower = self.motion.plan_cartesian_path(
                            q_above,
                            q_release,
                            gripper=self.gripper,
                            target=self.carried.name,
                            allow_target_contact=True
                        )

                        if lower is None:
                            continue

                        transport = self.motion.plan_joint_path(
                            q_start,
                            q_above,
                            gripper=self.gripper,
                            target=self.carried.name,
                            attempts=40
                        )

                        if transport is None:
                            continue

                        print(
                            "Delivery plan found.",
                            flush=True
                        )

                        print(
                            "Release clearance (mm):",
                            clearance * 1000
                        )

                        return {
                            "transport": transport,
                            "lower": lower,
                            "q_above": q_above,
                            "q_release": q_release
                        }

        return None