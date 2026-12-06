import argparse
import numpy as np
import mujoco

from simulation.simulator import DelilahSimulator
from control.grasp_planner import GraspPlanner
from control.collision_checker import CollisionChecker
from control.motion_planner import MotionPlanner
from kinematics.forward_kinematics import grasp_position


def target_contacts(robot, name):

    model = robot.model
    data = robot.data

    target_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        name
    )

    contacts = []

    for i in range(data.ncon):

        contact = data.contact[i]

        g1 = int(contact.geom1)
        g2 = int(contact.geom2)

        if g1 < 0 or g2 < 0:
            continue

        b1 = int(model.geom_bodyid[g1])
        b2 = int(model.geom_bodyid[g2])

        if target_id not in (b1, b2):
            continue

        other = g2 if b1 == target_id else g1

        geom_name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            other
        ) or f"geom_{other}"

        force = np.zeros(6)

        mujoco.mj_contactForce(
            model,
            data,
            i,
            force
        )

        contacts.append({
            "geometry": geom_name,
            "distance": float(contact.dist),
            "normal_force": float(force[0])
        })

    return contacts


def print_contacts(robot, name):

    contacts = target_contacts(robot, name)

    print("\nTarget contacts:")

    if not contacts:
        print("No contacts detected.")

    for contact in contacts:

        print(
            contact["geometry"],
            "| Distance (mm):",
            round(contact["distance"] * 1000, 3),
            "| Normal force (N):",
            round(contact["normal_force"], 4)
        )


def find_plan(robot, planner, checker, motion, name):

    config = robot.objects[name]

    candidates = planner.generate_candidates(
        name,
        config
    )

    q_home = robot.joint_angles()

    print(
        "Kinematic candidates:",
        len(candidates)
    )

    for index, candidate in enumerate(
        candidates, 1
    ):

        print(
            f"Checking candidate "
            f"{index}/{len(candidates)}",
            flush=True
        )

        q_approach = candidate["q_approach"]
        q_grasp = candidate["q_grasp"]

        if not checker.configuration_safe(
            q_approach,
            gripper=100,
            target=name
        ):
            continue

        if not checker.configuration_safe(
            q_grasp,
            gripper=100,
            target=name
        ):
            continue

        approach = motion.plan_cartesian_path(
            q_approach,
            q_grasp,
            gripper=100,
            target=name
        )

        if approach is None:
            continue

        if not checker.gripper_motion_safe(
            q_grasp,
            start_percent=100,
            end_percent=0,
            target=name
        ):
            continue

        home = motion.plan_joint_path(
            q_home,
            q_approach,
            gripper=100,
            target=name
        )

        if home is None:
            continue

        return candidate, home, approach

    return None


def position_error(robot, q):

    expected = grasp_position(q)
    actual = robot.grasp_position()

    return np.linalg.norm(
        expected - actual
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--object",
        default="tissues"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--view",
        action="store_true"
    )

    args = parser.parse_args()

    np.set_printoptions(
        precision=4,
        suppress=True
    )

    robot = DelilahSimulator(
        view=args.view,
        seed=args.seed
    )

    try:

        name = robot.aliases.get(
            args.object,
            args.object
        )

        if name not in robot.objects:
            raise ValueError(
                f"Unknown object: {name}"
            )

        robot.set_gripper(100)
        robot.settle(1.0)

        planner = GraspPlanner(robot)

        checker = CollisionChecker(
            support_z=planner.surface_z,
            robot=robot
        )

        motion = MotionPlanner(
            robot,
            checker
        )

        print("\n===== PHYSICAL GRASP TEST =====")
        print("Target:", name)
        print("Seed:", args.seed)

        initial = robot.object_state(
            name
        )["position"].copy()

        print(
            "Initial object position:",
            initial
        )

        print("\n===== PLANNING =====")

        plan = find_plan(
            robot,
            planner,
            checker,
            motion,
            name
        )

        if plan is None:

            print("No screened grasp found.")
            return

        candidate, home, approach = plan

        print("Plan found.")
        print("Pitch:", candidate["pitch"])
        print("Yaw offset:", candidate["yaw_offset"])

        print("\n===== MOVING TO APPROACH =====")

        robot.execute_trajectory(
            home,
            gripper=100
        )

        robot.settle(1.0)

        error = position_error(
            robot,
            candidate["q_approach"]
        )

        print(
            "TCP tracking error (mm):",
            error * 1000
        )

        if error > 0.005:
            print("FAILED: Approach tracking error.")
            return

        print("\n===== MOVING TO GRASP =====")

        robot.execute_trajectory(
            approach,
            gripper=100
        )

        robot.settle(1.0)

        error = position_error(
            robot,
            candidate["q_grasp"]
        )

        print(
            "TCP tracking error (mm):",
            error * 1000
        )

        if error > 0.005:
            print("FAILED: Grasp tracking error.")
            return

        before_close = robot.object_state(
            name
        )["position"].copy()

        print(
            "Object displacement before closing (mm):",
            np.linalg.norm(
                before_close - initial
            ) * 1000
        )

        print_contacts(robot, name)

        if np.linalg.norm(
            before_close - initial
        ) > 0.005:

            print("FAILED: Object disturbed during approach.")
            return

        print("\n===== CLOSING GRIPPER =====")

        q_grasp = robot.joint_angles()

        for percent in np.linspace(
            100, 0, 101
        ):

            robot.command(
                q_grasp,
                percent
            )

            robot.step(
                realtime=robot.view
            )

        robot.settle(2.0)

        print_contacts(robot, name)

        contacts = target_contacts(
            robot, name
        )

        fixed_contact = any(
            "Wrist_Roll_08c-v1_pad"
            == c["geometry"]
            and c["normal_force"] > 0.01
            for c in contacts
        )

        moving_contact = any(
            "Moving_Jaw_08d-v1_pad"
            == c["geometry"]
            and c["normal_force"] > 0.01
            for c in contacts
        )

        print(
            "Fixed jaw contact:",
            fixed_contact
        )

        print(
            "Moving jaw contact:",
            moving_contact
        )

        if not (
            fixed_contact and moving_contact
        ):

            print(
                "FAILED: Both jaw contacts "
                "were not established."
            )

            return

        print("\n===== PLANNING LIFT =====")

        actual_gripper = float(
            robot.sim.get_state()[
                "arm_position"
            ][5]
        )

        print(
            "Actual gripper position (%):",
            actual_gripper
        )

        lift = motion.plan_cartesian_path(
            robot.joint_angles(),
            candidate["q_lift"],
            gripper=actual_gripper,
            target=name,
            allow_target_contact=True
        )

        if lift is None:

            print(
                "FAILED: No screened lift trajectory."
            )

            print(
                "Last collision:",
                checker.last_collision
            )

            return

        print("\n===== LIFTING OBJECT =====")

        for q in lift["position"]:

            robot.command(q, 0)

            robot.step(
                realtime=robot.view
            )

            collisions = checker.detect_collisions

            checker.sync_state()

            unexpected = collisions(
                target=name,
                allow_target_contact=True
            )

            if unexpected:

                print(
                    "FAILED: Unexpected contact "
                    "during lift."
                )

                print(unexpected)

                robot.command(
                    robot.joint_angles(),
                    0
                )

                return

        robot.settle(2.0)

        final = robot.object_state(
            name
        )["position"].copy()

        lifted = final[2] - initial[2]

        print("\n===== FINAL RESULTS =====")

        print(
            "Initial object position:",
            initial
        )

        print(
            "Final object position:",
            final
        )

        print(
            "Object lift height (mm):",
            lifted * 1000
        )

        print_contacts(robot, name)

        contacts = target_contacts(
            robot, name
        )

        fixed_contact = any(
            c["geometry"] == "Wrist_Roll_08c-v1_pad"
            and c["normal_force"] > 0.01
            for c in contacts
        )

        moving_contact = any(
            c["geometry"] == "Moving_Jaw_08d-v1_pad"
            and c["normal_force"] > 0.01
            for c in contacts
        )

        retained = (
            fixed_contact and moving_contact
        )

        print(
            "Object retained:",
            retained
        )

        success = (
            lifted >= 0.05
            and retained
        )

        print(
            "Physical grasp result:",
            "PASSED" if success else "FAILED"
        )

    finally:

        if args.view:

            print(
                "\nClose the viewer to exit."
            )

            while robot.sim.viewer_is_open():

                robot.step(
                    realtime=True
                )

        robot.close()


if __name__ == "__main__":
    main()