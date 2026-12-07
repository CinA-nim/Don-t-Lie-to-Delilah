from pathlib import Path
import tempfile

import numpy as np
import yaml
import mujoco

from lekiwi_sim.simulator import (
    LeKiwiSim,
    DEFAULT_MODEL
)

from simulation.scene_builder import build_scene

from simulation.object_randomizer import (
    randomize_objects
)

from control.gravity_compensation import (
    GravityCompensation
)


ROOT = Path(__file__).resolve().parents[1]


def load_configuration():

    with open(
        ROOT / "config" / "objects.yaml"
    ) as file:

        objects = yaml.safe_load(file)

    with open(
        ROOT / "config" / "environment.yaml"
    ) as file:

        environment = yaml.safe_load(file)

    return objects, environment


class DelilahSimulator:

    def __init__(
        self,
        view=False,
        seed=42,
        gravity_compensation=True
    ):

        config, self.environment = (
            load_configuration()
        )

        self.objects = config["objects"]
        self.aliases = config["aliases"]

        self.view = view

        self.control_dt = self.environment[
            "simulation"
        ]["control_dt"]

        placements = randomize_objects(
            self.objects,
            self.environment,
            seed
        )

        spec = build_scene(
            DEFAULT_MODEL,
            self.objects,
            self.environment,
            placements
        )

        with tempfile.NamedTemporaryFile(
            suffix=".xml",
            prefix="delilah_",
            dir=Path(DEFAULT_MODEL).parent,
            delete=False
        ) as file:

            model_path = Path(file.name)

        try:

            model_path.write_text(
                spec.to_xml()
            )

            self.sim = LeKiwiSim(
                model_path=model_path,
                control_dt=self.control_dt,
                scene="empty"
            )

        finally:

            model_path.unlink(
                missing_ok=True
            )

        self.model = self.sim.model
        self.data = self.sim.data

        for name in (
            "Wrist_Roll_08c-v1_pad",
            "Moving_Jaw_08d-v1_pad"
        ):
            geom_id = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_GEOM,
                name
            )
            if geom_id < 0:
                raise RuntimeError(
                    f"Gripper contact geometry not found: {name}"
                )
            self.model.geom_friction[geom_id] = [
                6.0,
                0.05,
                0.001
            ]

        self.sim.set_command(
            base=[0, 0, 0]
        )

        self.gravity = GravityCompensation(
            self
        )

        self.gravity.set_enabled(
            gravity_compensation
        )

        if view:
            self.sim.open_viewer()

    def joint_angles(self):

        return np.radians(
            self.sim.get_state()[
                "arm_position"
            ][:5]
        )

    def world_to_base(self, point):

        return self.sim.world_to_base(
            point
        )

    def base_to_world(self, point):

        return self.sim.base_to_world(
            point
        )

    def world_vector_to_base(self, vector):

        return (
            self.world_to_base(vector)
            - self.world_to_base([0, 0, 0])
        )

    def fingertip_position(self):

        return self.sim.get_state()[
            "fingertip_in_base"
        ]

    def grasp_position(self):

        position = self.sim.get_state()[
            "gripper_position"
        ]

        return self.world_to_base(
            position
        )

    def object_state(self, name):

        body_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            name
        )

        if body_id < 0:

            raise ValueError(
                f"Unknown object: {name}"
            )

        return {
            "position":
                self.data.xpos[body_id].copy(),

            "rotation":
                self.data.xmat[body_id]
                .reshape(3, 3).copy()
        }

    def command(self, q, gripper):

        arm = np.append(
            np.degrees(q),
            np.clip(gripper, 0, 100)
        )

        self.sim.set_command(
            arm=arm,
            base=[0, 0, 0]
        )

    def step(self, n=1, realtime=None):

        if realtime is None:
            realtime = self.view

        for _ in range(n):

            self.gravity.apply()

            self.sim.step(
                n=1,
                realtime=realtime
            )

    def settle(self, seconds):

        count = int(
            np.ceil(
                seconds / self.control_dt
            )
        )

        self.step(count)

    def set_gripper(self, percent):

        self.command(
            self.joint_angles(),
            percent
        )

        self.settle(
            self.environment["motion"][
                "gripper_time"
            ]
        )

    def execute_trajectory(
        self,
        trajectory,
        gripper
    ):

        for q in trajectory["position"]:

            self.command(
                q,
                gripper
            )

            self.step()

    def object_in_tray(self, name, tray):

        position = self.object_state(
            name
        )["position"]

        x, y = tray["center_world"]

        inside_x = (
            abs(position[0] - x)
            < tray["length"] / 2
            - tray["wall_thickness"]
        )

        inside_y = (
            abs(position[1] - y)
            < tray["width"] / 2
            - tray["wall_thickness"]
        )

        maximum_z = (
            tray["bottom_thickness"]
            + self.objects[name][
                "dimensions"
            ][2]
            + 0.02
        )

        return bool(
            inside_x
            and inside_y
            and 0 <= position[2] <= maximum_z
        )

    def close(self):

        self.gravity.clear()

        self.sim.close()