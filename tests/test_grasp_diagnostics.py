import argparse
from collections import Counter
import numpy as np

from simulation.simulator import DelilahSimulator
from control.grasp_planner import GraspPlanner
from control.collision_checker import CollisionChecker
from control.motion_planner import MotionPlanner


def diagnose(robot, name):

    planner = GraspPlanner(robot)

    checker = CollisionChecker(
        support_z=planner.surface_z,
        robot=robot
    )

    motion = MotionPlanner(robot, checker)

    print("Generating candidates...", flush=True)

    candidates = planner.generate_candidates(
        name, robot.objects[name]
    )

    q_start = robot.joint_angles()

    failures = Counter()
    contacts = Counter()
    passed = 0

    def reject(stage, index):

        failures[stage] += 1
        details = checker.last_collision or {}

        print(f"Candidate {index}: {stage}")

        for contact in details.get("contacts", []):

            g1 = contact["geom1"]
            g2 = contact["geom2"]

            pair = tuple(sorted([g1, g2]))
            contacts[(stage, pair)] += 1

            print(
                f"  {g1} <-> {g2}"
                f" | Penetration: "
                f"{contact['penetration'] * 1000:.3f} mm"
            )

        if details.get("reason"):
            print("  Reason:", details["reason"])

    print("\n" + "=" * 60)
    print("OBJECT:", name)
    print("Dimensions:", robot.objects[name]["dimensions"])
    print("Position:", robot.object_state(name)["position"])
    print("Candidates:", len(candidates))
    print("=" * 60)

    for index, candidate in enumerate(candidates, 1):

        print(
            f"\nCandidate {index}/{len(candidates)}"
            f" | Pitch: {candidate['pitch']}"
            f" | Yaw offset: {candidate['yaw_offset']}",
            flush=True
        )

        qa = candidate["q_approach"]
        qg = candidate["q_grasp"]

        print("Grasp target:", candidate["target"])
        print("Grasp joints (deg):", np.degrees(qg))

        checker.last_collision = None

        if not checker.configuration_safe(
            qa,
            gripper=100,
            target=name
        ):
            reject("Approach configuration", index)
            continue

        if not checker.configuration_safe(
            qg,
            gripper=100,
            target=name
        ):
            reject("Grasp configuration", index)
            continue

        checker.last_collision = None

        approach = motion.plan_cartesian_path(
            qa,
            qg,
            gripper=100,
            target=name
        )

        if approach is None:
            reject("Cartesian approach", index)
            continue

        checker.last_collision = None

        if not checker.gripper_motion_safe(
            qg,
            start_percent=100,
            end_percent=0,
            target=name
        ):
            reject("Gripper closure", index)
            continue

        checker.last_collision = None

        home = motion.plan_joint_path(
            q_start,
            qa,
            gripper=100,
            target=name
        )

        if home is None:
            reject("Home to approach", index)
            continue

        passed += 1
        print("PASSED: Grasp screening")

    print("\n===== DIAGNOSTIC SUMMARY =====")
    print("Object:", name)
    print("Total candidates:", len(candidates))
    print("Passed:", passed)
    print("Rejected:", len(candidates) - passed)

    print("\nRejection stages:")

    for stage, count in failures.most_common():
        print(f"  {stage}: {count}")

    print("\nMost frequent collision pairs:")

    for (stage, pair), count in contacts.most_common(15):

        print(
            f"  {stage}: "
            f"{pair[0]} <-> {pair[1]}"
            f" | Count: {count}"
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--object", default="all")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    np.set_printoptions(
        precision=4,
        suppress=True
    )

    names = [
        "sunflower",
        "reeses",
        "dino",
        "tissues"
    ]

    if args.object != "all":
        names = [args.object]

    print("\n===== DELILAH GRASP DIAGNOSTICS =====")
    print("Seed:", args.seed)
    print("Objects:", names, flush=True)

    for name in names:

        print(
            f"\nInitializing simulation for {name}...",
            flush=True
        )

        robot = DelilahSimulator(
            view=False,
            seed=args.seed
        )

        try:

            target = robot.aliases.get(name, name)

            if target not in robot.objects:
                raise ValueError(
                    f"Unknown object: {target}"
                )

            robot.set_gripper(100)
            robot.settle(1.0)

            diagnose(robot, target)

        finally:

            robot.close()

    print("\n===== ALL DIAGNOSTICS COMPLETED =====")


if __name__ == "__main__":
    main()
