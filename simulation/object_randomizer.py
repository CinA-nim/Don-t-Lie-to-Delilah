import numpy as np


def randomize_objects(objects, environment, seed=42):
    rng = np.random.default_rng(seed)

    config = environment["placement"]
    placements = {}

    for name, obj in objects.items():
        length, width, height = obj["dimensions"]

        radius = np.hypot(length, width) / 2

        for _ in range(1000):
            x = rng.uniform(*config["x_range"])
            y = rng.uniform(*config["y_range"])

            valid = True

            for previous in placements.values():
                distance = np.linalg.norm(
                    np.array([x, y])
                    - previous["position"][:2]
                )

                minimum = (
                    radius
                    + previous["radius"]
                    + config["minimum_separation"]
                )

                if distance < minimum:
                    valid = False
                    break

            if valid:
                yaw = (
                    rng.uniform(-np.pi, np.pi)
                    if config["random_yaw"]
                    else 0.0
                )

                placements[name] = {
                    "position": np.array([
                        x, y,
                        environment["simulation"][
                            "support_z_world"
                        ] + height / 2
                    ]),
                    "yaw": yaw,
                    "radius": radius
                }

                break

        else:
            raise RuntimeError(
                f"Could not place {name}"
            )

    return placements