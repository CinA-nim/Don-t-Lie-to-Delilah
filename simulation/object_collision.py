import mujoco

from lekiwi_sim.simulator import (
    BIT_WORLD,
    BIT_JAW,
    BIT_ARM_PROXY,
    GRASP_SOLREF,
    GRASP_SOLIMP
)

GRASP_FRICTION = [6.0, 0.05, 0.001]


def enable_collision(geom):

    geom.contype = BIT_WORLD

    geom.conaffinity = (
        BIT_WORLD | BIT_JAW | BIT_ARM_PROXY
    )

    geom.friction = GRASP_FRICTION
    geom.condim = 4
    geom.solref = GRASP_SOLREF
    geom.solimp = GRASP_SOLIMP


def disable_box(spec, name):

    geom = spec.geom(name + "_geom")

    geom.contype = 0
    geom.conaffinity = 0

    geom.rgba = [0, 0, 0, 0]


def add_dino_collision(spec):

    disable_box(spec, "dino")

    components = [
        "dino_body",
        "dino_head",
        "dino_snout",
        "dino_belly",
        "dino_arm_-1",
        "dino_arm_1",
        "dino_wing_-1",
        "dino_wing_1",
        "dino_tail"
    ]

    for name in components:

        geom = spec.geom(name)

        enable_collision(geom)

    body = spec.body("dino")

    for sign in [-1, 1]:

        geom = body.add_geom(
            name=f"dino_support_{sign}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[
                sign * 0.014,
                0.004,
                -0.060
            ],
            size=[
                0.014,
                0.017,
                0.010
            ],
            mass=0.0,
            rgba=[0, 0, 0, 0]
        )

        enable_collision(geom)

    return spec


def add_sunflower_collision(spec):
    disable_box(spec, "sunflower")

    head = spec.body("sunflower").add_geom(
        name="sunflower_head_collision",
        type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        pos=[0, 0, 0.032],
        size=[0.039, 0.018, 0.045],
        mass=0.0,
        rgba=[0, 0, 0, 0]
    )
    enable_collision(head)

    stem = spec.body("sunflower").add_geom(
        name="sunflower_stem_collision",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        pos=[0, 0, -0.035],
        size=[0.0035, 0.032, 0],
        mass=0.0,
        rgba=[0, 0, 0, 0]
    )
    enable_collision(stem)

    return spec


def apply_object_collision(spec, names):

    if "dino" in names:
        add_dino_collision(spec)

    if "sunflower" in names:
        add_sunflower_collision(spec)

    return spec