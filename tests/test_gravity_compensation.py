import numpy as np

from simulation.simulator import DelilahSimulator

from control.collision_checker import (
    CollisionChecker
)

from control.motion_planner import MotionPlanner

from kinematics.forward_kinematics import (
    grasp_position
)


TARGET_DEG = np.array([
    -19.088462,
    -16.741698,
    29.782741,
    77.626028,
    102.616842
])


def run_test(enabled):

    robot = DelilahSimulator(
        view=False,
        seed=42,
        gravity_compensation=enabled
    )

    try:

        robot.settle(1.0)

        q_target = np.radians(
            TARGET_DEG
        )

        checker = CollisionChecker(
            support_z=robot.world_to_base(
                [0, 0, 0]
            )[2],
            robot=robot
        )

        motion = MotionPlanner(
            robot,
            checker
        )

        trajectory = motion.plan_joint_path(
            robot.joint_angles(),
            q_target,
            gripper=100,
            target="tissues"
        )

        if trajectory is None:

            raise RuntimeError(
                "No screened approach trajectory."
            )

        initial = robot.object_state(
            "tissues"
        )["position"].copy()

        print("\nGravity compensation:", enabled)

        for q in trajectory["position"]:

            robot.command(q, 100)
            robot.step()

            checker.sync_state()

            collisions = checker.detect_collisions(
                target="tissues",
                allow_target_contact=False
            )

            if collisions:

                raise RuntimeError(
                    f"Unexpected contact: {collisions}"
                )

        robot.settle(3.0)

        checker.sync_state()

        collisions = checker.detect_collisions(
            target="tissues",
            allow_target_contact=False
        )

        if collisions:

            raise RuntimeError(
                f"Unexpected contact: {collisions}"
            )

        q_actual = robot.joint_angles()

        joint_error = np.degrees(
            q_actual - q_target
        )

        tcp_target = grasp_position(
            q_target
        )

        tcp_actual = robot.grasp_position()

        tcp_fk = grasp_position(
            q_actual
        )

        tracking_error = np.linalg.norm(
            tcp_target - tcp_actual
        )

        fk_error = np.linalg.norm(
            tcp_fk - tcp_actual
        )

        final = robot.object_state(
            "tissues"
        )["position"]

        displacement = np.linalg.norm(
            final - initial
        )

        print(
            "Desired joints (deg):",
            TARGET_DEG
        )

        print(
            "Actual joints (deg):",
            np.degrees(q_actual)
        )

        print(
            "Joint errors (deg):",
            joint_error
        )

        print(
            "Maximum joint error (deg):",
            np.max(np.abs(joint_error))
        )

        print(
            "Gravity compensation torque:",
            robot.gravity.last_torque
        )

        print(
            "TCP tracking error (mm):",
            tracking_error * 1000
        )

        print(
            "FK calibration error (mm):",
            fk_error * 1000
        )

        print(
            "Object displacement (mm):",
            displacement * 1000
        )

        return tracking_error

    finally:

        robot.close()


def main():

    np.set_printoptions(
        precision=6,
        suppress=True
    )

    print(
        "===== GRAVITY COMPENSATION TEST ====="
    )

    print("\n===== WITHOUT COMPENSATION =====")

    error_before = run_test(False)

    print("\n===== WITH COMPENSATION =====")

    error_after = run_test(True)

    improvement = 100 * (
        error_before - error_after
    ) / max(error_before, 1e-12)

    print("\n===== FINAL RESULTS =====")

    print(
        "Before compensation (mm):",
        error_before * 1000
    )

    print(
        "After compensation (mm):",
        error_after * 1000
    )

    print(
        "Improvement (%):",
        improvement
    )

    print(
        "Tracking result:",
        "PASSED"
        if error_after < 0.002
        else "NEEDS TUNING"
    )


if __name__ == "__main__":
    main()