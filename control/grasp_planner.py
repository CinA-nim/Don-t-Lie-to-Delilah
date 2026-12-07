import numpy as np

from kinematics.inverse_kinematics import inverse_kinematics

from kinematics.forward_kinematics import (
    grasp_position,
    fingertip_position,
    grasp_transform,
    JOINT_LIMITS
)


class GraspPlanner:

    def __init__(self, robot):
        self.robot = robot
        self.motion = robot.environment["motion"]

        self.surface_z = robot.world_to_base([
            0,
            0,
            robot.environment["simulation"]["support_z_world"]
        ])[2]

        self.minimum_clearance = 0.002

    def get_target(self, name, config):
        state = self.robot.object_state(name)

        offset = np.array([
            0,
            0,
            config["grasp_height"]
            - config["dimensions"][2] / 2
        ])

        target_world = (
            state["position"]
            + state["rotation"] @ offset
        )

        return self.robot.world_to_base(target_world)

    def clearance(self, q):
        tip = fingertip_position(q)
        tcp = grasp_position(q)

        return float(
            min(tip[2], tcp[2]) - self.surface_z
        )

    def check_clearance(self, q):
        return self.clearance(q) >= self.minimum_clearance

    def joint_limit_penalty(self, q):
        lower = JOINT_LIMITS[:, 0]
        upper = JOINT_LIMITS[:, 1]

        normalized = (q - lower) / (upper - lower)

        return float(
            np.sum((2 * normalized - 1)**8)
        )

    def joint_limit_margin(self, q):
        lower = JOINT_LIMITS[:, 0]
        upper = JOINT_LIMITS[:, 1]

        margin = np.minimum(
            q - lower,
            upper - q
        )

        return float(np.min(np.degrees(margin)))

    def clearance_penalty(self, q):
        clearance = self.clearance(q)

        preferred_clearance = 0.010

        shortage = max(
            0.0,
            preferred_clearance - clearance
        )

        return shortage / preferred_clearance

    def prioritize_tissue_candidates(self, candidates, config):
        state = self.robot.object_state("tissues")
        dimensions = np.asarray(
            config["dimensions"],
            dtype=float
        )

        def priority(candidate):
            jaw_world = (
                self.robot.base_to_world(candidate["jaw_axis"])
                - self.robot.base_to_world([0, 0, 0])
            )
            local_axis = state["rotation"].T @ jaw_world
            projected_width = np.sum(
                np.abs(local_axis) * dimensions
            )

            return (
                projected_width,
                abs(candidate["pitch"] + 90),
                candidate["score"]
            )

        return sorted(candidates, key=priority)

    def solve_pose(self, target, q_initial,
                   direction, jaw_axis):

        result = inverse_kinematics(
            target,
            q_initial=q_initial,
            direction=direction,
            jaw_axis=jaw_axis,
            attempts=3,
            max_iterations=150
        )

        if not result["success"]:
            return None

        if not self.check_clearance(result["q"]):
            return None

        return result

    def generate_nominal_candidates(self, name, config):
        target = self.get_target(name, config)
        q_initial = self.robot.joint_angles()

        radial_yaw = np.arctan2(
            target[1], target[0]
        )

        if name == "reeses":
            pitches = [
                0, -10, -20, -30,
                -45, -60, -75, -90
            ]
        else:
            pitches = [
                -90, -75, -60, -45,
                -30, -15, 0
            ]

        nominal_approach = self.motion[
            "approach_distance"
        ]

        nominal_lift = self.motion[
            "lift_distance"
        ]

        approach_distances = [
            nominal_approach,
            nominal_approach * 5 / 7,
            nominal_approach * 3 / 7
        ]

        lift_distances = [
            nominal_lift,
            nominal_lift * 0.75,
            nominal_lift * 0.5
        ]

        candidates = []

        for yaw_offset in [0, -15, 15, -30, 30]:

            yaw = radial_yaw + np.radians(
                yaw_offset
            )

            for pitch_deg in pitches:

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

                    result = self.solve_pose(
                        target,
                        q_initial,
                        direction,
                        jaw_axis
                    )

                    if result is None:
                        continue

                    q_grasp = result["q"]

                    R = grasp_transform(
                        q_grasp
                    )[:3, :3]

                    actual_direction = R[:, 2]
                    actual_jaw = R[:, 0]

                    approach_options = []

                    for distance in approach_distances:

                        approach = (
                            target
                            - distance * actual_direction
                        )

                        test = self.solve_pose(
                            approach,
                            q_grasp,
                            actual_direction,
                            actual_jaw
                        )

                        if test is not None:

                            q = test["q"]

                            cost = (
                                self.joint_limit_penalty(q)
                                + 0.5 * np.linalg.norm(
                                    q - q_grasp
                                )
                                + 2.0 * (
                                    1 - distance
                                    / nominal_approach
                                )
                            )

                            approach_options.append({
                                "cost": cost,
                                "position": approach,
                                "distance": distance,
                                "q": q
                            })

                    if not approach_options:
                        continue

                    lift_options = []

                    for distance in lift_distances:

                        lift = target + np.array([
                            0, 0, distance
                        ])

                        test = self.solve_pose(
                            lift,
                            q_grasp,
                            actual_direction,
                            actual_jaw
                        )

                        if test is not None:

                            q = test["q"]

                            cost = (
                                self.joint_limit_penalty(q)
                                + 0.5 * np.linalg.norm(
                                    q - q_grasp
                                )
                                + 2.0 * (
                                    1 - distance
                                    / nominal_lift
                                )
                            )

                            lift_options.append({
                                "cost": cost,
                                "position": lift,
                                "distance": distance,
                                "q": q
                            })

                    if not lift_options:
                        continue

                    best_approach = min(
                        approach_options,
                        key=lambda x: x["cost"]
                    )

                    best_lift = min(
                        lift_options,
                        key=lambda x: x["cost"]
                    )

                    q_approach = best_approach["q"]
                    q_lift = best_lift["q"]

                    motion_cost = (
                        np.linalg.norm(
                            q_approach - q_initial
                        )
                        + np.linalg.norm(
                            q_grasp - q_approach
                        )
                        + np.linalg.norm(
                            q_lift - q_grasp
                        )
                    )

                    limit_cost = (
                        self.joint_limit_penalty(
                            q_approach
                        )
                        + self.joint_limit_penalty(
                            q_grasp
                        )
                        + self.joint_limit_penalty(
                            q_lift
                        )
                    )

                    distance_cost = (
                        1 - best_approach["distance"]
                        / nominal_approach
                        + 1 - best_lift["distance"]
                        / nominal_lift
                    )

                    minimum_margin = min(
                        self.joint_limit_margin(
                            q_approach
                        ),
                        self.joint_limit_margin(
                            q_grasp
                        ),
                        self.joint_limit_margin(
                            q_lift
                        )
                    )

                    margin_cost = max(
                        0.0,
                        5.0 - minimum_margin
                    ) / 5.0

                    score = (
                        result["error"] * 1000
                        + 0.1 * result[
                            "direction_error_deg"
                        ]
                        + 0.1 * result[
                            "jaw_error_deg"
                        ]
                        + 0.5 * motion_cost
                        + limit_cost
                        + 2.0 * distance_cost
                        + 3.0 * margin_cost
                        + 2.0 * self.clearance_penalty(
                            q_grasp
                        )
                    )

                    candidates.append({
                        "name": name,
                        "score": score,
                        "pitch": pitch_deg,
                        "yaw_offset": yaw_offset,
                        "jaw_sign": sign,
                        "target": target,
                        "direction": actual_direction,
                        "jaw_axis": actual_jaw,
                        "approach": best_approach[
                            "position"
                        ],
                        "lift": best_lift["position"],
                        "approach_distance": best_approach[
                            "distance"
                        ],
                        "lift_distance": best_lift[
                            "distance"
                        ],
                        "q_approach": q_approach,
                        "q_grasp": q_grasp,
                        "q_lift": q_lift,
                        "position_error": result["error"],
                        "direction_error": result[
                            "direction_error_deg"
                        ],
                        "jaw_error": result[
                            "jaw_error_deg"
                        ],
                        "clearance": self.clearance(
                            q_grasp
                        ),
                        "joint_limit_margin_deg": (
                            minimum_margin
                        )
                    })

        candidates.sort(
            key=lambda c: c["score"]
        )

        return candidates

    def generate_candidates(self, name, config):

        if name == "tissues":

            candidates = self.generate_nominal_candidates(
                name, config
            )

            if candidates:
                return self.prioritize_tissue_candidates(
                    candidates, config
                )

        from .object_grasp_planner import ObjectGraspPlanner

        candidates = ObjectGraspPlanner(self).generate_candidates(
            name, config
        )

        if candidates:
            if name == "tissues":
                return self.prioritize_tissue_candidates(
                    candidates, config
                )
            return candidates

        if name in {"sunflower", "dino"}:
            return []

        from .adaptive_grasp import AdaptiveGraspPlanner

        candidates = AdaptiveGraspPlanner(self).generate_candidates(
            name, config
        )
        if name == "tissues":
            return self.prioritize_tissue_candidates(
                candidates, config
            )
        return candidates

    def plan(self, name, config):

        candidates = self.generate_candidates(
            name, config
        )

        if not candidates:
            raise RuntimeError(
                f"No feasible grasp found for {name}"
            )

        return candidates[0]