import numpy as np

from kinematics.forward_kinematics import (
    grasp_position,
    grasp_transform,
    JOINT_LIMITS
)

from kinematics.inverse_kinematics import (
    inverse_kinematics
)

from .trajectory import generate_trajectory


class MotionPlanner:

    def __init__(self, robot, checker):

        self.robot = robot
        self.checker = checker

        self.dt = robot.control_dt

        self.duration = robot.environment[
            "motion"
        ]["minimum_duration"]

        self.rng = np.random.default_rng(42)

    def joint_trajectory(self, start, end):

        return generate_trajectory(
            start,
            end,
            duration=self.duration,
            dt=self.dt
        )

    def validate(
        self,
        trajectory,
        gripper=100.0,
        target=None,
        allow_target_contact=False
    ):

        return self.checker.trajectory_safe(
            trajectory,
            gripper=gripper,
            target=target,
            allow_target_contact=allow_target_contact
        )

    def combine(self, trajectories):

        time = []
        position = []
        velocity = []
        acceleration = []

        elapsed = 0.0

        for index, trajectory in enumerate(
            trajectories
        ):

            start = 0 if index == 0 else 1

            time.extend(
                trajectory["time"][start:]
                + elapsed
            )

            position.extend(
                trajectory["position"][start:]
            )

            velocity.extend(
                trajectory["velocity"][start:]
            )

            acceleration.extend(
                trajectory["acceleration"][start:]
            )

            elapsed += trajectory["duration"]

        return {
            "time": np.asarray(time),
            "position": np.asarray(position),
            "velocity": np.asarray(velocity),
            "acceleration": np.asarray(acceleration),
            "duration": elapsed
        }

    def plan_joint_path(
        self,
        start,
        end,
        gripper=100.0,
        target=None,
        attempts=150
    ):

        direct = self.joint_trajectory(
            start, end
        )

        if self.validate(
            direct,
            gripper,
            target
        ):
            return direct

        lower = JOINT_LIMITS[:, 0]
        upper = JOINT_LIMITS[:, 1]

        middle = (start + end) / 2

        for attempt in range(attempts):

            if attempt % 3 == 0:

                waypoint = self.rng.uniform(
                    lower, upper
                )

            else:

                waypoint = middle + self.rng.normal(
                    0,
                    np.radians(35),
                    size=5
                )

                waypoint = np.clip(
                    waypoint,
                    lower,
                    upper
                )

            if not self.checker.configuration_safe(
                waypoint,
                gripper=gripper,
                target=target
            ):
                continue

            first = self.joint_trajectory(
                start, waypoint
            )

            if not self.validate(
                first,
                gripper,
                target
            ):
                continue

            second = self.joint_trajectory(
                waypoint, end
            )

            if not self.validate(
                second,
                gripper,
                target
            ):
                continue

            return self.combine([
                first, second
            ])

        return None

    def plan_cartesian_path(
        self,
        q_start,
        q_end,
        gripper=100.0,
        target=None,
        spacing=0.005,
        allow_target_contact=False
    ):

        start = grasp_position(q_start)
        end = grasp_position(q_end)

        rotation = grasp_transform(
            q_end
        )[:3, :3]

        direction = rotation[:, 2]
        jaw_axis = rotation[:, 0]

        distance = np.linalg.norm(
            end - start
        )

        count = max(
            2,
            int(np.ceil(distance / spacing))
        )

        waypoints = np.linspace(
            start, end, count + 1
        )

        configurations = [q_start]

        q = q_start.copy()

        for point in waypoints[1:-1]:

            result = inverse_kinematics(
                point,
                q_initial=q,
                direction=direction,
                jaw_axis=jaw_axis,
                tolerance=0.001,
                attempts=3,
                max_iterations=150
            )

            if not result["success"]:
                return None

            q_next = result["q"]

            difference = np.max(
                np.abs(
                    np.degrees(q_next - q)
                )
            )

            if difference > 15.0:
                return None

            configurations.append(q_next)

            q = q_next

        if np.max(
            np.abs(
                np.degrees(q_end - q)
            )
        ) > 15.0:
            return None

        configurations.append(q_end)

        trajectories = []

        for start_q, end_q in zip(
            configurations[:-1],
            configurations[1:]
        ):

            segment = generate_trajectory(
                start_q,
                end_q,
                duration=0.15,
                dt=self.dt
            )

            if not self.validate(
                segment,
                gripper=gripper,
                target=target,
                allow_target_contact=allow_target_contact
            ):
                return None

            trajectories.append(segment)

        return self.combine(trajectories)