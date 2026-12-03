import numpy as np

from .robot_parameters import (
    DOF,
    HOME,
    BASE_HOME,
    MOBILE_HOME,
    LOWER_LIMITS,
    UPPER_LIMITS,
    TOLERANCE,
    APPROACH_HEIGHT,
    LIFT_HEIGHT,
    DELIVERY_CLEARANCE,
    ARM_DURATION,
    MOBILE_DURATION,
    GRIPPER_DURATION,
    DELIVERY_POSITION,
    BASE_LOWER_LIMITS,
    BASE_UPPER_LIMITS,
    DEFAULT_GRIPPER_ROTATION
)

from .forward_kinematics import (
    end_effector_position,
    mobile_end_effector_position,
    base_transformation
)

from .inverse_kinematics import (
    inverse_kinematics,
    mobile_inverse_kinematics
)

from .trajectory import (
    generate_trajectory,
    generate_mobile_trajectory,
    calculate_cartesian_path,
    calculate_mobile_cartesian_path,
    verify_arm_trajectory,
    verify_mobile_trajectory
)

from .gripper import (
    OPEN_WIDTH,
    CLOSED_WIDTH,
    width_to_joint_position,
    generate_gripper_trajectory_full,
    verify_gripper_trajectory
)


# Validate configuration or position vector
def validate_vector(vector, size, name):

    vector = np.asarray(vector, dtype=float)

    if vector.shape != (size,):
        raise ValueError(
            f"{name} must contain {size} values."
        )

    if not np.all(np.isfinite(vector)):
        raise ValueError(f"Invalid {name}.")

    return vector.copy()


# Validate arm joint configuration
def validate_arm_configuration(q):

    q = validate_vector(q, DOF, "arm configuration")

    if np.any(q < LOWER_LIMITS - 1e-9):
        raise ValueError("Arm joint below minimum limit.")

    if np.any(q > UPPER_LIMITS + 1e-9):
        raise ValueError("Arm joint above maximum limit.")

    return q


# Validate mobile base configuration
def validate_base_configuration(q_base, base_bounds):

    q_base = validate_vector(
        q_base, 3, "base configuration"
    )

    lower, upper = base_bounds

    if np.any(q_base < lower - 1e-9):
        raise ValueError("Base configuration below limit.")

    if np.any(q_base > upper + 1e-9):
        raise ValueError("Base configuration above limit.")

    return q_base


# Validate mobile workspace limits
def validate_base_bounds(base_bounds):

    lower = validate_vector(
        base_bounds[0], 3, "base lower limits"
    )

    upper = validate_vector(
        base_bounds[1], 3, "base upper limits"
    )

    if np.any(lower >= upper):
        raise ValueError("Invalid base workspace limits.")

    return lower, upper


# Validate gripper rotation
def validate_gripper_rotation(rotation):

    if not np.isfinite(rotation):
        raise ValueError("Invalid gripper rotation.")

    if not LOWER_LIMITS[-1] <= rotation <= UPPER_LIMITS[-1]:
        raise ValueError(
            "Gripper rotation is outside joint limits."
        )

    return float(rotation)


# Convert world coordinates to base coordinates
def world_to_base_position(position, q_base):

    position = validate_vector(
        position, 3, "world position"
    )

    T_W0 = base_transformation(q_base)

    # Invert the base transformation
    T_0W = np.linalg.inv(T_W0)

    # Convert position to homogeneous coordinates
    position_h = np.append(position, 1.0)

    return (T_0W @ position_h)[:3]


# Convert base coordinates to world coordinates
def base_to_world_position(position, q_base):

    position = validate_vector(
        position, 3, "base position"
    )

    T_W0 = base_transformation(q_base)

    position_h = np.append(position, 1.0)

    return (T_W0 @ position_h)[:3]


# Calculate pick-and-place waypoints
def calculate_waypoints(object_position, delivery_position):

    object_position = validate_vector(
        object_position, 3, "object position"
    )

    delivery_position = validate_vector(
        delivery_position, 3, "delivery position"
    )

    # Position above the object
    approach = object_position + np.array([
        0.0, 0.0, APPROACH_HEIGHT
    ])

    # Position after lifting the object
    lift = object_position + np.array([
        0.0, 0.0, LIFT_HEIGHT
    ])

    # Position above the delivery location
    transport = delivery_position + np.array([
        0.0, 0.0, DELIVERY_CLEARANCE
    ])

    return {
        "approach": approach,
        "grasp": object_position,
        "lift": lift,
        "transport": transport,
        "delivery": delivery_position,
        "retreat": transport.copy()
    }


# Calculate a stationary-base arm trajectory
def plan_arm_motion(
        stage,
        q_start,
        target,
        gripper_rotation=None):

    q_start = validate_arm_configuration(q_start)

    target = validate_vector(
        target, 3, "target position"
    )

    # Preserve current gripper rotation if unspecified
    if gripper_rotation is None:
        gripper_rotation = q_start[-1]

    gripper_rotation = validate_gripper_rotation(
        gripper_rotation
    )

    # Calculate target joint configuration
    q_end, success, error = inverse_kinematics(
        target,
        q_start,
        gripper_rotation=gripper_rotation
    )

    if not success:
        raise RuntimeError(
            f"Arm IK failed during {stage}. "
            f"Error: {error * 1000:.6f} mm"
        )

    # Generate smooth joint trajectory
    time, positions, velocities, accelerations = (
        generate_trajectory(
            q_start,
            q_end,
            duration=ARM_DURATION,
            steps=150
        )
    )

    # Verify motion limits
    verify_arm_trajectory(
        positions,
        velocities,
        accelerations
    )

    # Calculate Cartesian path
    path = calculate_cartesian_path(positions)

    final_error = np.linalg.norm(
        target - path[-1]
    )

    if final_error > TOLERANCE:
        raise RuntimeError(
            f"Final position error during {stage}."
        )

    return {
        "stage": stage,
        "type": "arm",
        "time": time,
        "positions": positions,
        "velocities": velocities,
        "accelerations": accelerations,
        "cartesian_path": path,
        "target": target.copy(),
        "final_q": q_end.copy(),
        "error": final_error
    }


# Generate coordinated base and arm motion
def plan_mobile_configuration_motion(
        stage,
        q_start,
        q_end,
        target=None):

    q_start = validate_vector(
        q_start, 3 + DOF, "mobile configuration"
    )

    q_end = validate_vector(
        q_end, 3 + DOF, "mobile configuration"
    )

    # Generate synchronized trajectory
    trajectory = generate_mobile_trajectory(
        q_start,
        q_end,
        duration=MOBILE_DURATION,
        steps=200
    )

    # Verify arm, base and wheel motion limits
    verify_mobile_trajectory(trajectory)

    # Calculate world-frame end-effector path
    path = calculate_mobile_cartesian_path(
        trajectory["positions"]
    )

    if target is None:
        target = mobile_end_effector_position(
            q_end[:3],
            q_end[3:]
        )

    target = validate_vector(
        target, 3, "world target"
    )

    final_error = np.linalg.norm(
        target - path[-1]
    )

    if final_error > TOLERANCE:
        raise RuntimeError(
            f"Final position error during {stage}."
        )

    # Store trajectory and planning information
    motion = trajectory.copy()

    motion.update({
        "stage": stage,
        "type": "mobile",
        "cartesian_path": path,
        "target": target.copy(),
        "final_q": q_end.copy(),
        "final_base": q_end[:3].copy(),
        "final_arm": q_end[3:].copy(),
        "error": final_error
    })

    return motion


# Plan mobile motion to a world-frame target
def plan_mobile_motion(
        stage,
        q_start,
        target,
        base_bounds,
        gripper_rotation=None,
        allow_base_motion=True):

    q_start = validate_vector(
        q_start, 3 + DOF, "mobile configuration"
    )

    target = validate_vector(
        target, 3, "world target"
    )

    base_bounds = validate_base_bounds(base_bounds)

    current_base = validate_base_configuration(
        q_start[:3],
        base_bounds
    )

    current_arm = validate_arm_configuration(
        q_start[3:]
    )

    if gripper_rotation is None:
        gripper_rotation = current_arm[-1]

    gripper_rotation = validate_gripper_rotation(
        gripper_rotation
    )

    # Try reaching the target without moving the base
    local_target = world_to_base_position(
        target,
        current_base
    )

    q_arm, success, error = inverse_kinematics(
        local_target,
        current_arm,
        gripper_rotation=gripper_rotation
    )

    # Keep base stationary if arm can reach target
    if success:

        q_end = np.concatenate([
            current_base,
            q_arm
        ])

    elif allow_base_motion:

        # Calculate complete mobile configuration
        q_end, success, error = (
            mobile_inverse_kinematics(
                target,
                q_initial=q_start,
                base_bounds=base_bounds,
                gripper_rotation=gripper_rotation
            )
        )

        if not success:
            raise RuntimeError(
                f"Mobile IK failed during {stage}. "
                f"Error: {error * 1000:.6f} mm"
            )

    else:

        raise RuntimeError(
            f"Stationary-base IK failed during {stage}. "
            f"Error: {error * 1000:.6f} mm"
        )

    # Verify final configurations
    validate_base_configuration(
        q_end[:3],
        base_bounds
    )

    validate_arm_configuration(
        q_end[3:]
    )

    # Generate complete motion
    return plan_mobile_configuration_motion(
        stage,
        q_start,
        q_end,
        target
    )


# Plan independent claw movement
def plan_gripper_motion(
        stage,
        start_width,
        end_width):

    # Generate complete claw trajectory
    trajectory = generate_gripper_trajectory_full(
        start_width,
        end_width,
        duration=GRIPPER_DURATION,
        steps=50
    )

    # Verify claw motion limits
    verify_gripper_trajectory(
        trajectory,
        start_width,
        end_width
    )

    motion = trajectory.copy()

    motion.update({
        "stage": stage,
        "type": "gripper",
        "final_width": float(
            trajectory["widths"][-1]
        )
    })

    return motion


# Plan independent gripper rotation
def plan_gripper_rotation(
        q_start,
        rotation,
        mobile=False):

    rotation = validate_gripper_rotation(
        rotation
    )

    size = 3 + DOF if mobile else DOF

    q_start = validate_vector(
        q_start, size, "robot configuration"
    )

    q_end = q_start.copy()

    # Change only the wrist rotation joint
    q_end[-1] = rotation

    if mobile:

        target = mobile_end_effector_position(
            q_start[:3],
            q_start[3:]
        )

        motion = plan_mobile_configuration_motion(
            "Align gripper",
            q_start,
            q_end,
            target
        )

    else:

        target = end_effector_position(q_start)

        time, positions, velocities, accelerations = (
            generate_trajectory(
                q_start,
                q_end,
                duration=ARM_DURATION,
                steps=150
            )
        )

        verify_arm_trajectory(
            positions,
            velocities,
            accelerations
        )

        path = calculate_cartesian_path(
            positions
        )

        motion = {
            "stage": "Align gripper",
            "type": "arm",
            "time": time,
            "positions": positions,
            "velocities": velocities,
            "accelerations": accelerations,
            "cartesian_path": path,
            "target": target.copy(),
            "final_q": q_end.copy(),
            "error": np.linalg.norm(
                target - path[-1]
            )
        }

    # Wrist roll should not change gripper position
    if not np.allclose(
        motion["cartesian_path"],
        target,
        atol=1e-6,
        rtol=0
    ):
        raise RuntimeError(
            "Gripper rotation changed grasp position."
        )

    return motion


# Plan return to home configuration
def plan_return_home(q_start, mobile=False):

    if mobile:

        return plan_mobile_configuration_motion(
            "Return home",
            q_start,
            MOBILE_HOME.copy()
        )

    time, positions, velocities, accelerations = (
        generate_trajectory(
            q_start,
            HOME,
            duration=ARM_DURATION,
            steps=150
        )
    )

    verify_arm_trajectory(
        positions,
        velocities,
        accelerations
    )

    path = calculate_cartesian_path(
        positions
    )

    return {
        "stage": "Return home",
        "type": "arm",
        "time": time,
        "positions": positions,
        "velocities": velocities,
        "accelerations": accelerations,
        "cartesian_path": path,
        "target": end_effector_position(HOME),
        "final_q": HOME.copy(),
        "error": np.linalg.norm(
            path[-1] - end_effector_position(HOME)
        )
    }


# Find a base pose that supports all local grasp stages
def select_working_base(
        q_start,
        targets,
        base_bounds,
        gripper_rotation):

    current_base = q_start[:3].copy()
    current_arm = q_start[3:].copy()

    # First consider keeping the base stationary
    candidates = [current_base]

    # Add candidate base poses from mobile IK
    for target in targets:

        q_candidate, success, _ = (
            mobile_inverse_kinematics(
                target,
                q_initial=q_start,
                base_bounds=base_bounds,
                gripper_rotation=gripper_rotation
            )
        )

        if success:
            candidates.append(
                q_candidate[:3].copy()
            )

    # Prefer candidates with smaller base movement
    candidates.sort(
        key=lambda base: (
            np.linalg.norm(
                base[:2] - current_base[:2]
            )
            + 0.15 * abs(
                base[2] - current_base[2]
            )
        )
    )

    # Check all targets from each candidate base pose
    for candidate in candidates:

        try:

            validate_base_configuration(
                candidate,
                base_bounds
            )

        except ValueError:
            continue

        q_arm = current_arm.copy()

        arm_solutions = []
        feasible = True

        for target in targets:

            local_target = world_to_base_position(
                target,
                candidate
            )

            q_arm, success, _ = inverse_kinematics(
                local_target,
                q_arm,
                gripper_rotation=gripper_rotation
            )

            if not success:
                feasible = False
                break

            arm_solutions.append(
                q_arm.copy()
            )

        # All waypoints must be reachable
        if feasible:

            return candidate, arm_solutions

    raise RuntimeError(
        "No tested base configuration can reach "
        "all required stationary-base waypoints."
    )


# Complete autonomous pick-and-place planner
def plan_pick_and_place(
        object_position,
        delivery_position=DELIVERY_POSITION,
        q_initial=None,
        initial_width=OPEN_WIDTH,
        object_width=None,
        gripper_rotation=DEFAULT_GRIPPER_ROTATION,
        mobile=False,
        base_bounds=None,
        return_home=True):

    # Validate requested positions
    waypoints = calculate_waypoints(
        object_position,
        delivery_position
    )

    # Validate claw configuration
    width_to_joint_position(initial_width)

    current_width = float(initial_width)

    # Use requested grasp width when available
    grasp_width = (
        CLOSED_WIDTH
        if object_width is None
        else float(object_width)
    )

    width_to_joint_position(grasp_width)

    # Validate wrist rotation
    gripper_rotation = validate_gripper_rotation(
        gripper_rotation
    )

    # Configure initial robot state
    if mobile:

        if q_initial is None:
            q_initial = MOBILE_HOME.copy()

        current_q = validate_vector(
            q_initial,
            3 + DOF,
            "mobile configuration"
        )

        if base_bounds is None:

            base_bounds = (
                BASE_LOWER_LIMITS.copy(),
                BASE_UPPER_LIMITS.copy()
            )

        base_bounds = validate_base_bounds(
            base_bounds
        )

        validate_base_configuration(
            current_q[:3],
            base_bounds
        )

        validate_arm_configuration(
            current_q[3:]
        )

        if return_home:

            validate_base_configuration(
                MOBILE_HOME[:3],
                base_bounds
            )

    else:

        if q_initial is None:
            q_initial = HOME.copy()

        current_q = validate_arm_configuration(
            q_initial
        )

    sequence = []

    # Append motion and update planned robot state
    def append_motion(motion):

        nonlocal current_q, current_width

        if motion["type"] == "gripper":

            motion["robot_configuration"] = (
                current_q.copy()
            )

            current_width = motion["final_width"]

        else:

            motion["gripper_width"] = current_width

            current_q = motion["final_q"].copy()

        sequence.append(motion)

    # -----------------------------------------
    # STAGE 1: OPEN CLAW
    # -----------------------------------------

    append_motion(
        plan_gripper_motion(
            "Open gripper",
            current_width,
            OPEN_WIDTH
        )
    )

    # -----------------------------------------
    # STAGES 2-6: APPROACH, ALIGN, GRASP, LIFT
    # -----------------------------------------

    if mobile:

        # Select one base pose for approach, grasp and lift
        pickup_base, pickup_solutions = (
            select_working_base(
                current_q,
                [
                    waypoints["approach"],
                    waypoints["grasp"],
                    waypoints["lift"]
                ],
                base_bounds,
                gripper_rotation
            )
        )

        # Preserve wrist angle until alignment stage
        approach_arm = pickup_solutions[0].copy()

        approach_arm[-1] = current_q[-1]

        approach_q = np.concatenate([
            pickup_base,
            approach_arm
        ])

        append_motion(
            plan_mobile_configuration_motion(
                "Approach object",
                current_q,
                approach_q,
                waypoints["approach"]
            )
        )

        # Rotate gripper independently
        append_motion(
            plan_gripper_rotation(
                current_q,
                gripper_rotation,
                mobile=True
            )
        )

        # Move to grasp without moving the base
        grasp_q = np.concatenate([
            pickup_base,
            pickup_solutions[1]
        ])

        append_motion(
            plan_mobile_configuration_motion(
                "Move to grasp",
                current_q,
                grasp_q,
                waypoints["grasp"]
            )
        )

        # Close claw to requested width
        append_motion(
            plan_gripper_motion(
                "Close gripper",
                current_width,
                grasp_width
            )
        )

        # Lift object without moving the base
        lift_q = np.concatenate([
            pickup_base,
            pickup_solutions[2]
        ])

        append_motion(
            plan_mobile_configuration_motion(
                "Lift object",
                current_q,
                lift_q,
                waypoints["lift"]
            )
        )

    else:

        # Stationary-base approach
        append_motion(
            plan_arm_motion(
                "Approach object",
                current_q,
                waypoints["approach"]
            )
        )

        append_motion(
            plan_gripper_rotation(
                current_q,
                gripper_rotation
            )
        )

        append_motion(
            plan_arm_motion(
                "Move to grasp",
                current_q,
                waypoints["grasp"],
                gripper_rotation
            )
        )

        append_motion(
            plan_gripper_motion(
                "Close gripper",
                current_width,
                grasp_width
            )
        )

        append_motion(
            plan_arm_motion(
                "Lift object",
                current_q,
                waypoints["lift"],
                gripper_rotation
            )
        )

    # -----------------------------------------
    # STAGES 7-10: TRANSPORT AND DELIVERY
    # -----------------------------------------

    if mobile:

        # Select one base pose for delivery and retreat
        delivery_base, delivery_solutions = (
            select_working_base(
                current_q,
                [
                    waypoints["transport"],
                    waypoints["delivery"],
                    waypoints["retreat"]
                ],
                base_bounds,
                gripper_rotation
            )
        )

        transport_q = np.concatenate([
            delivery_base,
            delivery_solutions[0]
        ])

        # Transport object using base and arm
        append_motion(
            plan_mobile_configuration_motion(
                "Transport object",
                current_q,
                transport_q,
                waypoints["transport"]
            )
        )

        # Lower object with stationary base
        delivery_q = np.concatenate([
            delivery_base,
            delivery_solutions[1]
        ])

        append_motion(
            plan_mobile_configuration_motion(
                "Lower object",
                current_q,
                delivery_q,
                waypoints["delivery"]
            )
        )

        # Release object
        append_motion(
            plan_gripper_motion(
                "Release object",
                current_width,
                OPEN_WIDTH
            )
        )

        # Retreat with stationary base
        retreat_q = np.concatenate([
            delivery_base,
            delivery_solutions[2]
        ])

        append_motion(
            plan_mobile_configuration_motion(
                "Retreat",
                current_q,
                retreat_q,
                waypoints["retreat"]
            )
        )

    else:

        append_motion(
            plan_arm_motion(
                "Transport object",
                current_q,
                waypoints["transport"],
                gripper_rotation
            )
        )

        append_motion(
            plan_arm_motion(
                "Lower object",
                current_q,
                waypoints["delivery"],
                gripper_rotation
            )
        )

        append_motion(
            plan_gripper_motion(
                "Release object",
                current_width,
                OPEN_WIDTH
            )
        )

        append_motion(
            plan_arm_motion(
                "Retreat",
                current_q,
                waypoints["retreat"],
                gripper_rotation
            )
        )

    # -----------------------------------------
    # FINAL STAGE: RETURN HOME
    # -----------------------------------------

    if return_home:

        append_motion(
            plan_return_home(
                current_q,
                mobile=mobile
            )
        )

    # Verify continuity of complete sequence
    verify_pick_and_place_sequence(
        sequence,
        q_initial,
        initial_width,
        mobile
    )

    return sequence


# Verify complete pick-and-place sequence
def verify_pick_and_place_sequence(
        sequence,
        q_initial,
        initial_width,
        mobile=False):

    current_q = np.asarray(
        q_initial,
        dtype=float
    ).copy()

    current_width = float(initial_width)

    tolerance = 1e-6

    stationary_base_stages = [
        "Align gripper",
        "Move to grasp",
        "Lift object",
        "Lower object",
        "Retreat"
    ]

    if not sequence:
        raise RuntimeError("Empty motion sequence.")

    for motion in sequence:

        # Verify valid stage duration
        assert motion["time"][0] == 0
        assert motion["time"][-1] > 0

        if motion["type"] == "gripper":

            # Verify claw movement continuity
            assert np.isclose(
                motion["widths"][0],
                current_width,
                atol=tolerance
            )

            # Robot must remain stationary
            assert np.allclose(
                motion["robot_configuration"],
                current_q,
                atol=tolerance
            )

            verify_gripper_trajectory(
                motion,
                current_width,
                motion["final_width"]
            ) if False else None

            # Verify numerical gripper trajectory
            gripper_data = {
                key: motion[key]
                for key in [
                    "time",
                    "positions",
                    "velocities",
                    "accelerations",
                    "widths",
                    "width_velocities",
                    "width_accelerations"
                ]
            }

            verify_gripper_trajectory(
                gripper_data,
                current_width,
                motion["final_width"]
            )

            current_width = motion["final_width"]

        else:

            # Verify robot configuration continuity
            assert np.allclose(
                motion["positions"][0],
                current_q,
                atol=tolerance
            )

            assert np.allclose(
                motion["positions"][-1],
                motion["final_q"],
                atol=tolerance
            )

            # Verify claw remains at current width
            assert np.isclose(
                motion["gripper_width"],
                current_width,
                atol=tolerance
            )

            # Verify Cartesian endpoint
            assert np.linalg.norm(
                motion["cartesian_path"][-1]
                - motion["target"]
            ) <= TOLERANCE

            if motion["type"] == "mobile":

                verify_mobile_trajectory(motion)

                # Verify stationary-base grasp stages
                if motion["stage"] in stationary_base_stages:

                    assert np.allclose(
                        motion["base_positions"],
                        motion["base_positions"][0],
                        atol=tolerance
                    )

                    assert np.allclose(
                        motion["wheel_velocities"],
                        0,
                        atol=tolerance
                    )

            elif motion["type"] == "arm":

                verify_arm_trajectory(
                    motion["positions"],
                    motion["velocities"],
                    motion["accelerations"]
                )

            else:

                raise ValueError(
                    "Unknown motion type."
                )

            current_q = motion["final_q"].copy()

    # Verify final claw width after releasing object
    assert np.isclose(
        current_width,
        OPEN_WIDTH,
        atol=tolerance
    )

    # Verify final home configuration when requested
    if sequence[-1]["stage"] == "Return home":

        expected_home = (
            MOBILE_HOME if mobile else HOME
        )

        assert np.allclose(
            current_q,
            expected_home,
            atol=tolerance
        )

    return True


# Calculate total planned duration
def calculate_sequence_duration(sequence):

    return sum(
        motion["time"][-1]
        for motion in sequence
    )


# Combine Cartesian paths from all movement stages
def calculate_sequence_cartesian_path(sequence):

    paths = [
        motion["cartesian_path"]
        for motion in sequence
        if motion["type"] in ("arm", "mobile")
    ]

    if not paths:
        return np.empty((0, 3))

    return np.vstack(paths)


# Display complete planned sequence
def print_sequence(sequence):

    print("\nPICK-AND-PLACE SEQUENCE")
    print("=" * 60)

    for i, motion in enumerate(sequence, start=1):

        print(f"\nStep {i}: {motion['stage']}")
        print(f"Motion type: {motion['type']}")

        print(
            f"Duration: "
            f"{motion['time'][-1]:.3f} s"
        )

        if motion["type"] == "mobile":

            print("Target world position (m):")
            print(motion["target"])

            print("Final base position (m):")
            print(motion["final_base"][:2])

            print("Final base heading (deg):")
            print(
                np.rad2deg(
                    motion["final_base"][2]
                )
            )

            print("Final arm angles (deg):")
            print(
                np.rad2deg(
                    motion["final_arm"]
                )
            )

            print("Achieved world position (m):")
            print(
                motion["cartesian_path"][-1]
            )

            print(
                f"Maximum wheel velocity: "
                f"{np.max(np.abs(motion['wheel_velocities'])):.6f} rad/s"
            )

            print(
                f"Position error: "
                f"{motion['error'] * 1000:.6f} mm"
            )

        elif motion["type"] == "arm":

            print("Target position (m):")
            print(motion["target"])

            print("Final arm angles (deg):")
            print(
                np.rad2deg(
                    motion["final_q"]
                )
            )

            print("Achieved position (m):")
            print(
                motion["cartesian_path"][-1]
            )

            print(
                f"Position error: "
                f"{motion['error'] * 1000:.6f} mm"
            )

        elif motion["type"] == "gripper":

            print(
                f"Initial claw width: "
                f"{motion['widths'][0]:.4f} m"
            )

            print(
                f"Final claw width: "
                f"{motion['final_width']:.4f} m"
            )

            print(
                f"Maximum finger velocity: "
                f"{np.max(np.abs(motion['velocities'])):.6f} m/s"
            )

    print("\n" + "=" * 60)

    print(
        f"Total stages: {len(sequence)}"
    )

    print(
        f"Total planned duration: "
        f"{calculate_sequence_duration(sequence):.3f} s"
    )

    print("Pick-and-place planning successful.")


# Plot complete pick-and-place trajectory
def plot_pick_and_place_sequence(
        sequence,
        object_position,
        delivery_position,
        title="Delilah Pick-and-Place"):

    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10, 8))

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    # Plot each Cartesian movement stage
    for motion in sequence:

        if motion["type"] in ("arm", "mobile"):

            path = motion["cartesian_path"]

            ax.plot(
                path[:, 0],
                path[:, 1],
                path[:, 2],
                label=motion["stage"]
            )

    # Object position
    ax.scatter(
        *object_position,
        color="red",
        s=100,
        label="Object"
    )

    # Delivery position
    ax.scatter(
        *delivery_position,
        color="green",
        s=100,
        label="Delivery"
    )

    # Plot mobile base path
    base_paths = [
        motion["base_positions"]
        for motion in sequence
        if motion["type"] == "mobile"
    ]

    if base_paths:

        base_path = np.vstack(base_paths)

        ax.plot(
            base_path[:, 0],
            base_path[:, 1],
            np.zeros(len(base_path)),
            linestyle="--",
            color="black",
            label="Mobile base path"
        )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(title)
    ax.legend(fontsize=8)

    plt.tight_layout()

    return fig


# ==========================================
# NUMERICAL TESTS
# ==========================================

if __name__ == "__main__":

    import matplotlib.pyplot as plt

    np.set_printoptions(
        precision=6,
        suppress=True
    )

    # -----------------------------------------
    # TEST 1: WAYPOINT CALCULATION
    # -----------------------------------------

    print("\nTEST 1: WAYPOINT CALCULATION")

    object_position = np.array([
        0.30, -0.15, 0.15
    ])

    waypoints = calculate_waypoints(
        object_position,
        DELIVERY_POSITION
    )

    for name, position in waypoints.items():

        print(f"{name}: {position}")

    assert np.allclose(
        waypoints["approach"],
        object_position + [0, 0, APPROACH_HEIGHT]
    )

    assert np.allclose(
        waypoints["lift"],
        object_position + [0, 0, LIFT_HEIGHT]
    )

    print("\nWaypoint calculation test passed.")

    # -----------------------------------------
    # TEST 2: COORDINATE TRANSFORMATIONS
    # -----------------------------------------

    print("\nTEST 2: COORDINATE TRANSFORMATIONS")

    q_base = np.array([
        0.5,
        0.3,
        np.deg2rad(30)
    ])

    local_position = np.array([
        0.2, 0.1, 0.3
    ])

    world_position = base_to_world_position(
        local_position,
        q_base
    )

    recovered_position = world_to_base_position(
        world_position,
        q_base
    )

    print("Original base-frame position:")
    print(local_position)

    print("World-frame position:")
    print(world_position)

    print("Recovered base-frame position:")
    print(recovered_position)

    assert np.allclose(
        local_position,
        recovered_position
    )

    print("\nCoordinate transformation test passed.")

    # -----------------------------------------
    # TEST 3: STATIONARY ARM PICK-AND-PLACE
    # -----------------------------------------

    print("\nTEST 3: STATIONARY ARM PICK-AND-PLACE")

    # Use example reachable arm positions
    arm_object = np.array([
        0.30, -0.15, 0.15
    ])

    arm_delivery = DELIVERY_POSITION.copy()

    arm_sequence = plan_pick_and_place(
        arm_object,
        arm_delivery,
        q_initial=HOME,
        object_width=0.050,
        gripper_rotation=np.deg2rad(90),
        mobile=False
    )

    print_sequence(arm_sequence)

    assert len(arm_sequence) == 11

    assert all(
        motion["type"] != "mobile"
        for motion in arm_sequence
    )

    print("\nStationary arm test passed.")

    plot_pick_and_place_sequence(
        arm_sequence,
        arm_object,
        arm_delivery,
        "Stationary Arm Pick-and-Place"
    )

    # -----------------------------------------
    # TEST 4: MOBILE PICK-AND-PLACE
    # -----------------------------------------

    print("\nTEST 4: MOBILE PICK-AND-PLACE")

    # Object outside stationary arm workspace
    mobile_object = np.array([
        0.70, 0.25, 0.15
    ])

    mobile_delivery = np.array([
        -0.30, 0.35, 0.15
    ])

    mobile_sequence = plan_pick_and_place(
        mobile_object,
        mobile_delivery,
        q_initial=MOBILE_HOME,
        object_width=0.050,
        gripper_rotation=np.deg2rad(90),
        mobile=True
    )

    print_sequence(mobile_sequence)

    assert len(mobile_sequence) == 11

    # Verify that the base actually moves
    assert any(
        np.max(
            np.abs(motion["wheel_velocities"])
        ) > 1e-6
        for motion in mobile_sequence
        if motion["type"] == "mobile"
    )

    print("\nMobile pick-and-place test passed.")

    plot_pick_and_place_sequence(
        mobile_sequence,
        mobile_object,
        mobile_delivery,
        "Mobile Manipulator Pick-and-Place"
    )

    # -----------------------------------------
    # TEST 5: INDEPENDENT GRIPPER ROTATION
    # -----------------------------------------

    print("\nTEST 5: INDEPENDENT GRIPPER ROTATION")

    rotation_motion = plan_gripper_rotation(
        MOBILE_HOME,
        np.deg2rad(90),
        mobile=True
    )

    assert np.isclose(
        rotation_motion["final_q"][-1],
        np.deg2rad(90)
    )

    assert np.allclose(
        rotation_motion["positions"][:, :-1],
        MOBILE_HOME[:-1]
    )

    assert np.allclose(
        rotation_motion["wheel_velocities"],
        0
    )

    print("\nIndependent gripper rotation test passed.")

    # -----------------------------------------
    # TEST 6: OBJECT WIDTH VALIDATION
    # -----------------------------------------

    print("\nTEST 6: OBJECT WIDTH VALIDATION")

    try:

        plan_pick_and_place(
            mobile_object,
            object_width=OPEN_WIDTH + 0.01,
            mobile=True
        )

    except ValueError as error:

        print("Invalid width correctly rejected:")
        print(error)

    else:

        raise AssertionError(
            "Invalid object width accepted."
        )

    print("\nObject width validation test passed.")

    # -----------------------------------------
    # TEST 7: UNREACHABLE TARGET
    # -----------------------------------------

    print("\nTEST 7: UNREACHABLE TARGET")

    try:

        plan_pick_and_place(
            [2.0, 2.0, 2.0],
            mobile=True
        )

    except (ValueError, RuntimeError) as error:

        print("Unreachable target correctly rejected:")
        print(error)

    else:

        raise AssertionError(
            "Unreachable target accepted."
        )

    print("\nUnreachable target test passed.")

    # -----------------------------------------
    # TEST 8: SEQUENCE CONTINUITY
    # -----------------------------------------

    print("\nTEST 8: SEQUENCE CONTINUITY")

    assert verify_pick_and_place_sequence(
        mobile_sequence,
        MOBILE_HOME,
        OPEN_WIDTH,
        mobile=True
    )

    print("\nSequence continuity test passed.")

    # -----------------------------------------
    # TEST 9: RETURN HOME
    # -----------------------------------------

    print("\nTEST 9: RETURN HOME")

    final_motion = mobile_sequence[-1]

    assert final_motion["stage"] == "Return home"

    assert np.allclose(
        final_motion["final_q"],
        MOBILE_HOME
    )

    print("Final mobile configuration:")
    print(final_motion["final_q"])

    print("\nReturn home test passed.")

    print("\nAll pick-and-place tests passed.")

    if plt.get_backend().lower() == "agg":

        print("\nNon-GUI backend detected.")
        print("Numerical tests completed.")

        plt.close("all")

    else:

        plt.show()
