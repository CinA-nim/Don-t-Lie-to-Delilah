import numpy as np
import mujoco

from control.collision_checker import CollisionChecker

from kinematics.forward_kinematics import (
    grasp_position,
    grasp_transform
)


class AdaptiveGraspPlanner:

    def __init__(self, planner):

        self.planner = planner
        self.robot = planner.robot

        self.checker = CollisionChecker(
            support_z=planner.surface_z,
            robot=self.robot
        )

        self.pad_id = mujoco.mj_name2id(
            self.robot.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "Wrist_Roll_08c-v1_pad"
        )

        if self.pad_id < 0:
            raise RuntimeError("Fixed jaw pad not found")

        self.pad_size = self.robot.model.geom_size[
            self.pad_id
        ].copy()

    def safe(self, q, name):

        return self.checker.configuration_safe(
            q,
            gripper=100,
            target=name,
            allow_target_contact=True
        )

    def fixed_pad_pose(self, q):

        self.checker.sync_state()
        self.checker.set_configuration(q, 100)

        data = self.checker.data

        position = data.geom_xpos[
            self.pad_id
        ].copy()

        rotation = data.geom_xmat[
            self.pad_id
        ].reshape(3, 3).copy()

        return position, rotation

    def object_radius(self, name, axis):

        state = self.robot.object_state(name)

        dimensions = np.asarray(
            self.robot.objects[name]["dimensions"]
        )

        axis = np.asarray(axis, dtype=float)
        axis /= np.linalg.norm(axis)

        axis_world = (
            self.robot.base_to_world(axis)
            - self.robot.base_to_world([0, 0, 0])
        )

        local_axis = state["rotation"].T @ axis_world

        return float(
            np.sum(
                np.abs(local_axis) * dimensions / 2
            )
        )

    def corrected_target(
        self,
        name,
        center,
        q,
        clearance
    ):

        T = grasp_transform(q)

        tcp = T[:3, 3]
        jaw = T[:3, 0]

        pad_world, pad_rotation = (
            self.fixed_pad_pose(q)
        )

        pad_base = self.robot.world_to_base(
            pad_world
        )

        jaw_world = (
            self.robot.base_to_world(jaw)
            - self.robot.base_to_world([0, 0, 0])
        )

        pad_radius = np.sum(
            np.abs(pad_rotation.T @ jaw_world)
            * self.pad_size
        )

        pad_offset = np.dot(
            pad_base - tcp, jaw
        )

        side = -1.0 if pad_offset < 0 else 1.0

        toward_object = -side * jaw

        pad_distance = (
            abs(pad_offset) - pad_radius
        )

        object_radius = self.object_radius(
            name, jaw
        )

        shift = (
            object_radius
            + clearance
            - pad_distance
        )

        corrected = (
            center
            - shift * toward_object
        )

        return corrected

    def height_offsets(self, name):

        if name == "reeses":
            return [0.0, 0.003, 0.006, 0.010]

        return [
            0.0,
            0.010,
            -0.010,
            0.020,
            -0.020
        ]

    def pitch_options(self, name):

        if name == "reeses":
            return [
                -30, -45, -60,
                -75, -90,
                -20, -10, 0
            ]

        return [
            -75, -60, -90,
            -45, -30, -15, 0
        ]

    def yaw_options(self, name):

        if name == "reeses":
            return [
                0, -15, 15,
                -30, 30,
                -45, 45,
                -60, 60,
                -90, 90
            ]

        return [
            0, -15, 15,
            -30, 30,
            -45, 45,
            -60, 60
        ]

    def solve(
        self,
        target,
        q_initial,
        direction,
        jaw
    ):

        return self.planner.solve_pose(
            target,
            q_initial,
            direction.copy(),
            jaw.copy()
        )

    def approach_options(
        self,
        name,
        target,
        q_grasp,
        direction,
        jaw
    ):

        options = []

        for distance in [
            0.09, 0.07, 0.05, 0.03
        ]:

            position = (
                target - distance * direction
            )

            result = self.solve(
                position,
                q_grasp,
                direction,
                jaw
            )

            if result is None:
                continue

            q = result["q"]

            if not self.safe(q, name):
                continue

            cost = (
                self.planner.joint_limit_penalty(q)
                + 0.5 * np.linalg.norm(q - q_grasp)
                + abs(0.07 - distance) * 10
            )

            options.append({
                "q": q,
                "position": position,
                "distance": distance,
                "cost": cost
            })

        return sorted(
            options,
            key=lambda option: option["cost"]
        )

    def lift_options(
        self,
        name,
        target,
        q_grasp,
        direction,
        jaw
    ):

        options = []

        for distance in [0.08, 0.07, 0.06]:

            position = target + np.array([
                0.0, 0.0, distance
            ])

            result = self.solve(
                position,
                q_grasp,
                direction,
                jaw
            )

            if result is None:
                continue

            q = result["q"]

            cost = (
                self.planner.joint_limit_penalty(q)
                + 0.5 * np.linalg.norm(q - q_grasp)
                + 2 * (1 - distance / 0.08)
            )

            options.append({
                "q": q,
                "position": position,
                "distance": distance,
                "cost": cost
            })

        return sorted(
            options,
            key=lambda option: option["cost"]
        )

    def generate_candidates(self, name, config):

        nominal = self.planner.get_target(
            name, config
        )

        q_initial = self.robot.joint_angles()

        radial_yaw = np.arctan2(
            nominal[1], nominal[0]
        )

        candidates = []
        attempted = 0

        print(
            f"Adaptive grasp search: {name}",
            flush=True
        )

        for height in self.height_offsets(name):

            center = nominal + np.array([
                0.0, 0.0, height
            ])

            print(
                f"Searching height offset: "
                f"{height * 1000:.1f} mm",
                flush=True
            )

            for yaw_offset in self.yaw_options(name):

                yaw = (
                    radial_yaw
                    + np.radians(yaw_offset)
                )

                for pitch_deg in self.pitch_options(name):

                    pitch = np.radians(pitch_deg)

                    direction = np.array([
                        np.cos(pitch) * np.cos(yaw),
                        np.cos(pitch) * np.sin(yaw),
                        np.sin(pitch)
                    ])

                    jaw = np.array([
                        -np.sin(yaw),
                        np.cos(yaw),
                        0.0
                    ])

                    for sign in [1, -1]:

                        jaw_axis = sign * jaw

                        initial = self.solve(
                            center,
                            q_initial,
                            direction,
                            jaw_axis
                        )

                        if initial is None:
                            continue

                        q_reference = initial["q"]

                        for clearance in [
                            0.002, 0.005, 0.008
                        ]:

                            corrected = self.corrected_target(
                                name,
                                center,
                                q_reference,
                                clearance
                            )

                            for depth in [
                                0.0, -0.010, 0.010
                            ]:

                                attempted += 1

                                target = (
                                    corrected
                                    + depth * direction
                                )

                                result = self.solve(
                                    target,
                                    q_reference,
                                    direction,
                                    jaw_axis
                                )

                                if result is None:
                                    continue

                                q_grasp = result["q"]

                                if not self.safe(
                                    q_grasp, name
                                ):
                                    continue

                                R = grasp_transform(
                                    q_grasp
                                )[:3, :3]

                                actual_direction = R[:, 2]
                                actual_jaw = R[:, 0]

                                target_actual = (
                                    grasp_position(q_grasp)
                                )

                                approaches = (
                                    self.approach_options(
                                        name,
                                        target_actual,
                                        q_grasp,
                                        actual_direction,
                                        actual_jaw
                                    )
                                )

                                if not approaches:
                                    continue

                                if not self.checker.gripper_motion_safe(
                                    q_grasp,
                                    start_percent=100,
                                    end_percent=0,
                                    target=name
                                ):
                                    continue

                                lifts = self.lift_options(
                                    name,
                                    target_actual,
                                    q_grasp,
                                    actual_direction,
                                    actual_jaw
                                )

                                if not lifts:
                                    continue

                                lift = lifts[0]

                                for approach in approaches:

                                    qa = approach["q"]
                                    ql = lift["q"]

                                    motion_cost = (
                                        np.linalg.norm(
                                            qa - q_initial
                                        )
                                        + np.linalg.norm(
                                            q_grasp - qa
                                        )
                                        + np.linalg.norm(
                                            ql - q_grasp
                                        )
                                    )

                                    margin = min(
                                        self.planner.joint_limit_margin(qa),
                                        self.planner.joint_limit_margin(q_grasp),
                                        self.planner.joint_limit_margin(ql)
                                    )

                                    score = (
                                        result["error"] * 1000
                                        + 0.1 * result["direction_error_deg"]
                                        + 0.1 * result["jaw_error_deg"]
                                        + 0.5 * motion_cost
                                        + approach["cost"]
                                        + lift["cost"]
                                        + abs(height) * 30
                                        + abs(depth) * 30
                                        + clearance * 20
                                        + max(0, 5 - margin)
                                    )

                                    candidates.append({
                                        "name": name,
                                        "score": score,
                                        "pitch": pitch_deg,
                                        "yaw_offset": yaw_offset,
                                        "jaw_sign": sign,
                                        "target": target_actual,
                                        "direction": actual_direction,
                                        "jaw_axis": actual_jaw,
                                        "approach": approach["position"],
                                        "lift": lift["position"],
                                        "approach_distance": approach["distance"],
                                        "lift_distance": lift["distance"],
                                        "q_approach": qa,
                                        "q_grasp": q_grasp,
                                        "q_lift": ql,
                                        "position_error": result["error"],
                                        "direction_error": result["direction_error_deg"],
                                        "jaw_error": result["jaw_error_deg"],
                                        "clearance": self.planner.clearance(q_grasp),
                                        "joint_limit_margin_deg": margin,
                                        "height_offset": height,
                                        "depth_offset": depth,
                                        "jaw_clearance": clearance
                                    })

                                print(
                                    f"Screened candidates: "
                                    f"{len(candidates)}",
                                    flush=True
                                )

                                if len(candidates) >= 40:

                                    candidates.sort(
                                        key=lambda c: c["score"]
                                    )

                                    print(
                                        "Adaptive attempts:",
                                        attempted
                                    )

                                    return candidates

        candidates.sort(
            key=lambda c: c["score"]
        )

        print("Adaptive attempts:", attempted)
        print("Screened candidates:", len(candidates))

        return candidates
