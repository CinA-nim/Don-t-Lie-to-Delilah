import argparse

import mujoco
import numpy as np

from unittest.mock import patch

from simulation.simulator import DelilahSimulator
from simulation.scene_builder import build_scene
from simulation.object_collision import (
    apply_object_collision
)


COLORS = {
    "dino": [1.0, 0.15, 0.15],
    "sunflower": [1.0, 0.65, 0.05],
    "tissues": [0.15, 0.85, 0.25],
    "reeses": [0.65, 0.25, 1.0]
}


def collision_enabled(model, geom_id):

    return bool(
        model.geom_contype[geom_id]
        or model.geom_conaffinity[geom_id]
    )


def configure_geometry(robot, mode):

    model = robot.model

    print("\n===== COLLISION GEOMETRY =====")

    for name in robot.objects:

        body_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            name
        )

        print(f"\nObject: {name}")

        print(
            "Mass (g):",
            model.body_mass[body_id] * 1000
        )

        print(
            "Inertia:",
            model.body_inertia[body_id]
        )

        print(
            "Center of mass:",
            model.body_ipos[body_id]
        )

        count = 0

        for geom_id in range(model.ngeom):

            if model.geom_bodyid[geom_id] != body_id:
                continue

            active = collision_enabled(
                model,
                geom_id
            )

            geom_name = mujoco.mj_id2name(
                model,
                mujoco.mjtObj.mjOBJ_GEOM,
                geom_id
            )

            if active:

                count += 1

                print(
                    "Collision component:",
                    geom_name
                )

                if mode == "collision":

                    model.geom_rgba[geom_id] = [
                        *COLORS[name], 1.0
                    ]

                elif mode == "overlay":

                    model.geom_rgba[geom_id] = [
                        *COLORS[name], 0.35
                    ]

            elif mode == "collision":

                model.geom_rgba[geom_id, 3] = 0.0

        print("Active collision components:", count)


def verify_stability(robot):

    initial = {
        name: robot.object_state(name)
        for name in robot.objects
    }

    robot.command(
        robot.joint_angles(),
        100
    )

    robot.settle(3.0)

    print("\n===== OBJECT STABILITY =====")

    for name in robot.objects:

        current = robot.object_state(name)

        displacement = np.linalg.norm(
            current["position"]
            - initial[name]["position"]
        )

        R = (
            initial[name]["rotation"].T
            @ current["rotation"]
        )

        angle = np.degrees(
            np.arccos(
                np.clip(
                    (np.trace(R) - 1) / 2,
                    -1,
                    1
                )
            )
        )

        upright = np.degrees(
            np.arccos(
                np.clip(
                    current["rotation"][2, 2],
                    -1,
                    1
                )
            )
        )

        passed = (
            displacement <= 0.005
            and upright <= 5.0
        )

        print(f"\nObject: {name}")

        print(
            "Displacement (mm):",
            displacement * 1000
        )

        print("Rotation (deg):", angle)
        print("Upright error (deg):", upright)
        print("Stable:", passed)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--mode",
        choices=[
            "overlay",
            "collision",
            "visual"
        ],
        default="collision"
    )

    parser.add_argument(
        "--compound",
        action="store_true"
    )

    args = parser.parse_args()

    def custom_scene(*pos, **kwargs):

        spec = build_scene(*pos, **kwargs)

        if args.compound:

            apply_object_collision(
                spec,
                ["dino"]
            )

        return spec

    with patch(
        "simulation.simulator.build_scene",
        custom_scene
    ):

        robot = DelilahSimulator(
            view=False,
            seed=args.seed
        )

    try:

        print(
            "Compound geometry:",
            args.compound
        )

        verify_stability(robot)

        configure_geometry(
            robot,
            args.mode
        )

        robot.sim.open_viewer()
        robot.view = True

        print("\nClose viewer to exit.")

        while robot.sim.viewer_is_open():

            robot.step()

    finally:

        robot.close()


if __name__ == "__main__":
    main()