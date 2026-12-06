import numpy as np
import mujoco

from lekiwi_sim.simulator import (
    BIT_WORLD,
    BIT_JAW,
    BIT_ARM_PROXY,
    MODEL_BASE_BODY,
    GRASP_SOLREF,
    GRASP_SOLIMP
)


def add_box(world, name, pos, size, color):

    return world.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=pos,
        size=size,
        rgba=color,
        contype=BIT_WORLD,
        conaffinity=(
            BIT_WORLD | BIT_JAW | BIT_ARM_PROXY
        ),
        friction=[1.0, 0.005, 0.0001]
    )


def build_scene(
    model_path,
    objects,
    environment,
    placements
):

    spec = mujoco.MjSpec.from_file(
        str(model_path)
    )

    base = spec.body(MODEL_BASE_BODY)

    if environment["simulation"]["fixed_base"]:

        for joint in list(base.joints):

            if joint.type == mujoco.mjtJoint.mjJNT_FREE:
                spec.delete(joint)

    world = spec.worldbody

    for name, obj in objects.items():

        placement = placements[name]
        yaw = placement["yaw"]

        body = world.add_body(
            name=name,
            pos=placement["position"],
            quat=[
                np.cos(yaw / 2),
                0,
                0,
                np.sin(yaw / 2)
            ]
        )

        body.add_freejoint(
            name=name + "_free"
        )

        body.add_geom(
            name=name + "_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=np.array(obj["dimensions"]) / 2,
            mass=obj["mass"],
            rgba=obj["color"],
            contype=BIT_WORLD,
            conaffinity=(
                BIT_WORLD | BIT_JAW | BIT_ARM_PROXY
            ),
            friction=[2.0, 0.05, 0.001],
            condim=4,
            solref=GRASP_SOLREF,
            solimp=GRASP_SOLIMP
        )

    tray = environment["tray"]

    x, y = tray["center_world"]

    length = tray["length"]
    width = tray["width"]
    bottom = tray["bottom_thickness"]
    wall = tray["wall_thickness"]
    height = tray["wall_height"]

    color = [0.25, 0.45, 0.65, 1.0]

    add_box(
        world,
        "tray_bottom",
        [x, y, bottom / 2],
        [length / 2, width / 2, bottom / 2],
        color
    )

    for sign in [-1, 1]:

        add_box(
            world,
            f"tray_x_{sign}",
            [
                x + sign * (length - wall) / 2,
                y,
                bottom + height / 2
            ],
            [wall / 2, width / 2, height / 2],
            color
        )

        add_box(
            world,
            f"tray_y_{sign}",
            [
                x,
                y + sign * (width - wall) / 2,
                bottom + height / 2
            ],
            [length / 2, wall / 2, height / 2],
            color
        )

    return spec