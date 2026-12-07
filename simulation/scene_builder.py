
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
from simulation.object_collision import apply_object_collision


BOX = mujoco.mjtGeom.mjGEOM_BOX
ELLIPSOID = mujoco.mjtGeom.mjGEOM_ELLIPSOID
SPHERE = mujoco.mjtGeom.mjGEOM_SPHERE
CYLINDER = mujoco.mjtGeom.mjGEOM_CYLINDER
CAPSULE = mujoco.mjtGeom.mjGEOM_CAPSULE


def visual_geom(
    body,
    name,
    geom_type,
    pos,
    size,
    color,
    quat=None
):

    params = {
        "name": name,
        "type": geom_type,
        "pos": pos,
        "size": size,
        "rgba": color,
        "mass": 0.0,
        "contype": 0,
        "conaffinity": 0,
        "group": 2
    }

    if quat is not None:
        params["quat"] = quat

    return body.add_geom(**params)


def rotation_y(angle):

    return [
        np.cos(angle / 2),
        0,
        np.sin(angle / 2),
        0
    ]


def rotation_x(angle):

    return [
        np.cos(angle / 2),
        np.sin(angle / 2),
        0,
        0
    ]


def add_sunflower(body):

    yellow = [1.0, 0.78, 0.04, 1.0]
    yellow_dark = [0.95, 0.60, 0.03, 1.0]
    brown = [0.38, 0.19, 0.07, 1.0]
    brown_light = [0.56, 0.32, 0.13, 1.0]
    green = [0.16, 0.48, 0.12, 1.0]
    green_light = [0.25, 0.62, 0.16, 1.0]

    head_z = 0.032

    visual_geom(
        body, "flower_center",
        ELLIPSOID,
        [0, 0, head_z],
        [0.025, 0.018, 0.025],
        brown
    )

    for i in range(12):

        angle = 2 * np.pi * i / 12

        x = 0.030 * np.sin(angle)
        z = head_z + 0.032 * np.cos(angle)

        visual_geom(
            body, f"flower_petal_{i}",
            ELLIPSOID,
            [x, 0, z],
            [0.009, 0.012, 0.013],
            yellow if i % 2 == 0 else yellow_dark,
            rotation_y(angle)
        )

        for side in [-1, 1]:

            visual_geom(
                body, f"flower_petal_stitch_{side}_{i}",
                ELLIPSOID,
                [
                    0.036 * np.sin(angle),
                    side * 0.011,
                    head_z + 0.038 * np.cos(angle)
                ],
                [0.002, 0.0006, 0.002],
                yellow_dark,
                rotation_y(angle)
            )

    visual_geom(
        body, "flower_stem",
        CAPSULE,
        [0, 0, -0.035],
        [0.0035, 0.032, 0],
        green
    )

    visual_geom(
        body, "flower_leaf_left",
        ELLIPSOID,
        [-0.014, 0, -0.033],
        [0.019, 0.004, 0.007],
        green_light,
        rotation_y(np.radians(25))
    )

    visual_geom(
        body, "flower_leaf_right",
        ELLIPSOID,
        [0.014, 0, -0.048],
        [0.019, 0.004, 0.007],
        green_light,
        rotation_y(np.radians(-25))
    )

    visual_geom(
        body, "flower_base",
        ELLIPSOID,
        [0, 0, -0.072],
        [0.026, 0.019, 0.005],
        green
    )

    for side in [-1, 1]:

        for i in range(4):

            radius = 0.005 + i * 0.005
            count = 6 + i * 4

            for j in range(count):

                angle = 2 * np.pi * j / count

                x = radius * np.cos(angle)
                z = radius * np.sin(angle)

                y = 0.018 * np.sqrt(
                    max(0, 1 - (radius / 0.025)**2)
                )

                visual_geom(
                    body,
                    f"flower_stitch_{side}_{i}_{j}",
                    SPHERE,
                    [x, side * y, head_z + z],
                    [0.0014, 0, 0],
                    brown_light
                )


def add_tissues(body):

    blue = [0.08, 0.38, 0.78, 1.0]
    dark_blue = [0.04, 0.19, 0.50, 1.0]
    light_blue = [0.25, 0.65, 0.95, 1.0]
    white = [0.98, 0.98, 1.0, 1.0]

    visual_geom(
        body, "tissue_wrapper",
        BOX,
        [0, 0, 0],
        [0.0265, 0.0105, 0.0525],
        blue
    )

    for sign in [-1, 1]:

        visual_geom(
            body, f"tissue_seam_{sign}",
            BOX,
            [0, 0, sign * 0.053],
            [0.0275, 0.011, 0.002],
            dark_blue
        )

        visual_geom(
            body, f"tissue_label_{sign}",
            ELLIPSOID,
            [0, sign * 0.0106, 0.012],
            [0.021, 0.0008, 0.013],
            white
        )

        for i in range(5):

            visual_geom(
                body,
                f"tissue_pattern_{sign}_{i}",
                BOX,
                [0, sign * 0.0107, -0.010 - i * 0.007],
                [0.021 - i * 0.002, 0.0005, 0.0018],
                light_blue
            )

    visual_geom(
        body, "tissue_opening",
        ELLIPSOID,
        [0, 0, 0.0535],
        [0.019, 0.007, 0.0015],
        white
    )


def add_reeses(body):

    gold = [0.90, 0.64, 0.12, 1.0]
    gold_light = [1.0, 0.82, 0.30, 1.0]
    gold_dark = [0.65, 0.40, 0.06, 1.0]
    orange = [1.0, 0.31, 0.02, 1.0]
    brown = [0.35, 0.14, 0.04, 1.0]

    layers = 12
    height = 0.017

    for i in range(layers):

        fraction = (i + 0.5) / layers
        radius = 0.0115 + 0.0030 * fraction
        z = -height / 2 + fraction * height

        visual_geom(
            body, f"reeses_layer_{i}",
            CYLINDER,
            [0, 0, z],
            [radius, height / (2 * layers), 0],
            gold
        )

    for i in range(24):

        angle = 2 * np.pi * i / 24

        visual_geom(
            body, f"reeses_foil_ridge_{i}",
            ELLIPSOID,
            [
                0.0128 * np.cos(angle),
                0.0128 * np.sin(angle),
                0
            ],
            [0.0012, 0.0012, 0.0075],
            gold_light if i % 2 == 0 else gold_dark
        )

    visual_geom(
        body, "reeses_top",
        CYLINDER,
        [0, 0, 0.008],
        [0.0145, 0.0005, 0],
        gold_light
    )

    visual_geom(
        body, "reeses_label",
        CYLINDER,
        [0, 0, 0.0085],
        [0.010, 0.00015, 0],
        orange
    )

    visual_geom(
        body, "reeses_label_center",
        ELLIPSOID,
        [0, 0, 0.00865],
        [0.0075, 0.0035, 0.00015],
        brown
    )


def add_dino(body):

    blue = [0.12, 0.46, 0.86, 1.0]
    light_blue = [0.38, 0.72, 0.95, 1.0]
    dark_blue = [0.06, 0.24, 0.55, 1.0]
    cream = [0.95, 0.91, 0.76, 1.0]
    black = [0.025, 0.025, 0.035, 1.0]
    white = [1.0, 1.0, 1.0, 1.0]

    visual_geom(
        body, "dino_body",
        ELLIPSOID,
        [0, 0, -0.024],
        [0.023, 0.019, 0.036],
        blue
    )

    for row, z in enumerate([-0.052, -0.038, -0.024, -0.010]):

        local_z = z + 0.024

        for column, x in enumerate([-0.010, 0.0, 0.010]):

            y = (
                0.019
                * np.sqrt(
                    1
                    - (x / 0.023) ** 2
                    - (local_z / 0.036) ** 2
                )
                + 0.0002
            )

            for side in [-1, 1]:

                visual_geom(
                    body,
                    f"dino_plush_stitch_{side}_{row}_{column}",
                    ELLIPSOID,
                    [x, side * y, z],
                    [0.002, 0.0006, 0.002],
                    light_blue if (row + column) % 2 == 0 else dark_blue
                )

    visual_geom(
        body, "dino_belly",
        ELLIPSOID,
        [0, 0.015, -0.025],
        [0.015, 0.006, 0.025],
        light_blue
    )

    visual_geom(
        body, "dino_head",
        ELLIPSOID,
        [0, -0.004, 0.036],
        [0.025, 0.018, 0.026],
        blue
    )

    visual_geom(
        body, "dino_snout",
        ELLIPSOID,
        [0, 0.012, 0.025],
        [0.023, 0.0105, 0.015],
        light_blue
    )

    for sign in [-1, 1]:

        visual_geom(
            body, f"dino_foot_{sign}",
            ELLIPSOID,
            [sign * 0.014, 0.004, -0.060],
            [0.014, 0.017, 0.010],
            blue
        )

        visual_geom(
            body, f"dino_arm_{sign}",
            ELLIPSOID,
            [sign * 0.023, 0.005, -0.018],
            [0.006, 0.009, 0.015],
            blue,
            rotation_y(sign * np.radians(20))
        )

        visual_geom(
            body, f"dino_wing_{sign}",
            ELLIPSOID,
            [sign * 0.020, -0.014, -0.009],
            [0.009, 0.005, 0.021],
            dark_blue,
            rotation_y(sign * np.radians(25))
        )

        visual_geom(
            body, f"dino_horn_{sign}",
            ELLIPSOID,
            [sign * 0.014, -0.005, 0.062],
            [0.0045, 0.0045, 0.008],
            cream,
            rotation_y(sign * np.radians(20))
        )

        visual_geom(
            body, f"dino_eye_{sign}",
            SPHERE,
            [sign * 0.017, 0.010, 0.044],
            [0.0045, 0, 0],
            black
        )

        visual_geom(
            body, f"dino_eye_highlight_{sign}",
            SPHERE,
            [sign * 0.017, 0.0135, 0.0455],
            [0.0014, 0, 0],
            white
        )

        visual_geom(
            body, f"dino_nostril_{sign}",
            SPHERE,
            [sign * 0.009, 0.021, 0.030],
            [0.0018, 0, 0],
            dark_blue
        )

    visual_geom(
        body, "dino_tail",
        ELLIPSOID,
        [0, -0.015, -0.047],
        [0.008, 0.007, 0.018],
        blue,
        rotation_x(np.radians(-25))
    )


def add_object_visuals(body, name):

    builders = {
        "sunflower": add_sunflower,
        "tissues": add_tissues,
        "reeses": add_reeses,
        "dino": add_dino
    }

    if name in builders:
        builders[name](body)


def add_box(world, name, pos, size, color):

    return world.add_geom(
        name=name,
        type=BOX,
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

        # Original v0.2.1 physical geometry.
        body.add_geom(
            name=name + "_geom",
            type=BOX,
            size=np.array(obj["dimensions"]) / 2,
            mass=obj["mass"],
            rgba=[*obj["color"][:3], 0.0],
            contype=BIT_WORLD,
            conaffinity=(
                BIT_WORLD | BIT_JAW | BIT_ARM_PROXY
            ),
            friction=[2.0, 0.05, 0.001],
            condim=4,
            solref=GRASP_SOLREF,
            solimp=GRASP_SOLIMP
        )

        # Appearance only.
        add_object_visuals(body, name)

    apply_object_collision(spec, objects)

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
