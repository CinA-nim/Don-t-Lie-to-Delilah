import numpy as np
import rclpy

from rclpy.node import Node
from sensor_msgs.msg import JointState
from geometry_msgs.msg import Point, Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import String, Float64, Float64MultiArray

from .robot_parameters import (
    DOF,
    HOME,
    BASE_HOME,
    MOBILE_HOME,
    ARM_DURATION,
    MOBILE_DURATION,
    DELIVERY_POSITION,
    BASE_LOWER_LIMITS,
    BASE_UPPER_LIMITS,
    DEFAULT_GRIPPER_ROTATION
)

from .forward_kinematics import (
    end_effector_position,
    mobile_end_effector_position,
    base_forward_kinematics
)

from .pick_and_place import (
    plan_pick_and_place,
    plan_arm_motion,
    plan_mobile_motion,
    plan_mobile_configuration_motion,
    plan_gripper_motion,
    plan_gripper_rotation,
    plan_return_home
)

from .gripper import (
    width_to_joint_position,
    OPEN_WIDTH,
    CLOSED_WIDTH
)


class ArmControlNode(Node):

    def __init__(self):

        super().__init__("arm_control_node")

        # Arm and claw joint names
        self.joint_names = [
            "joint_2",
            "joint_3",
            "joint_4",
            "joint_5",
            "joint_6",
            "left_finger_joint"
        ]

        # Mobile base wheel names
        self.wheel_names = [
            "wheel_1_joint",
            "wheel_2_joint",
            "wheel_3_joint"
        ]

        # Initial arm configuration
        self.current_q = HOME.copy()

        # Initial mobile base configuration
        self.current_base = BASE_HOME.copy()

        # Initial claw opening
        self.current_width = OPEN_WIDTH

        # Current arm velocities
        self.arm_velocities = np.zeros(DOF)

        # Current wheel positions and velocities
        self.wheel_positions = np.zeros(3)
        self.wheel_velocities = np.zeros(3)

        # Current base velocity in body coordinates
        self.base_velocity = np.zeros(3)

        # Current finger velocity
        self.finger_velocity = 0.0

        # Mobile workspace limits
        self.base_bounds = (
            BASE_LOWER_LIMITS.copy(),
            BASE_UPPER_LIMITS.copy()
        )

        # Active trajectory storage
        self.motion = None
        self.motion_start = None

        # Autonomous sequence storage
        self.sequence = []
        self.sequence_index = 0
        self.sequence_active = False

        # Previous timer update
        self.last_update_time = self.get_time()

        # Configurable pick-and-place parameters
        self.declare_parameter(
            "mobile_pick_and_place",
            True
        )

        self.declare_parameter(
            "object_width",
            0.050
        )

        self.declare_parameter(
            "gripper_rotation",
            float(DEFAULT_GRIPPER_ROTATION)
        )

        self.declare_parameter(
            "delivery_position",
            DELIVERY_POSITION.tolist()
        )

        self.declare_parameter(
            "return_home",
            True
        )

        # ==========================================
        # ROS2 PUBLISHERS
        # ==========================================

        # Publish simulated joint positions
        self.joint_publisher = self.create_publisher(
            JointState,
            "/joint_states",
            10
        )

        # Publish robot status
        self.status_publisher = self.create_publisher(
            String,
            "/robot_status",
            10
        )

        # Publish simulated wheel velocities
        self.wheel_publisher = self.create_publisher(
            Float64MultiArray,
            "/wheel_velocities",
            10
        )

        # Publish simulated mobile base velocity
        self.velocity_publisher = self.create_publisher(
            Twist,
            "/cmd_vel",
            10
        )

        # Publish simulated base odometry
        self.odom_publisher = self.create_publisher(
            Odometry,
            "/odom",
            10
        )

        # Publish world-frame gripper position
        self.position_publisher = self.create_publisher(
            Point,
            "/end_effector_position",
            10
        )

        # ==========================================
        # ROS2 SUBSCRIBERS
        # ==========================================

        # Stationary arm Cartesian target
        self.target_subscription = self.create_subscription(
            Point,
            "/target_position",
            self.target_callback,
            10
        )

        # Mobile manipulator Cartesian target
        self.mobile_target_subscription = (
            self.create_subscription(
                Point,
                "/mobile_target_position",
                self.mobile_target_callback,
                10
            )
        )

        # Independent claw commands
        self.gripper_subscription = self.create_subscription(
            String,
            "/gripper_command",
            self.gripper_callback,
            10
        )

        # Adjustable claw width
        self.width_subscription = self.create_subscription(
            Float64,
            "/gripper_width",
            self.gripper_width_callback,
            10
        )

        # Independent gripper rotation
        self.rotation_subscription = self.create_subscription(
            Float64,
            "/gripper_rotation",
            self.gripper_rotation_callback,
            10
        )

        # Arm commands
        self.arm_subscription = self.create_subscription(
            String,
            "/arm_command",
            self.arm_callback,
            10
        )

        # Complete robot commands
        self.robot_subscription = self.create_subscription(
            String,
            "/robot_command",
            self.robot_callback,
            10
        )

        # Autonomous pick-and-place requests
        self.pick_subscription = self.create_subscription(
            Point,
            "/pick_and_place",
            self.pick_and_place_callback,
            10
        )

        # Update robot at 50 Hz
        self.timer = self.create_timer(
            0.02,
            self.update_robot
        )

        self.get_logger().info(
            "Delilah mobile manipulator controller started."
        )

        self.get_logger().info(
            "Simulation mode: no physical motor feedback."
        )

        self.get_logger().info(
            "Waiting for robot commands."
        )

        self.publish_status("Robot ready.")

    # ==========================================
    # GENERAL HELPER FUNCTIONS
    # ==========================================

    def publish_status(self, status):

        msg = String()
        msg.data = str(status)

        self.status_publisher.publish(msg)
        self.get_logger().info(str(status))

    def get_time(self):

        return self.get_clock().now().nanoseconds / 1e9

    def is_busy(self):

        return (
            self.motion is not None
            or self.sequence_active
        )

    def reject_if_busy(self):

        if self.is_busy():

            self.publish_status("Robot busy.")

            return True

        return False

    def get_mobile_configuration(self):

        return np.concatenate([
            self.current_base,
            self.current_q
        ])

    def get_target(self, msg):

        target = np.array([
            msg.x,
            msg.y,
            msg.z
        ], dtype=float)

        if not np.all(np.isfinite(target)):

            raise ValueError(
                "Invalid target coordinates."
            )

        return target

    def reset_velocities(self):

        self.arm_velocities = np.zeros(DOF)
        self.wheel_velocities = np.zeros(3)
        self.base_velocity = np.zeros(3)
        self.finger_velocity = 0.0

    # ==========================================
    # TRAJECTORY EXECUTION
    # ==========================================

    def start_motion(self, motion):

        motion_type = motion["type"]

        if motion_type not in (
            "arm",
            "mobile",
            "gripper"
        ):

            raise ValueError(
                "Invalid motion type."
            )

        time = np.asarray(
            motion["time"],
            dtype=float
        )

        if (
            time.ndim != 1
            or len(time) < 2
            or not np.all(np.isfinite(time))
            or not np.isclose(time[0], 0.0)
            or np.any(np.diff(time) <= 0)
        ):

            raise ValueError(
                "Invalid trajectory time vector."
            )

        # Verify trajectory starts at current state
        if motion_type == "arm":

            if not np.allclose(
                motion["positions"][0],
                self.current_q,
                atol=1e-6
            ):

                raise ValueError(
                    "Arm trajectory starting state mismatch."
                )

        elif motion_type == "mobile":

            if not np.allclose(
                motion["positions"][0],
                self.get_mobile_configuration(),
                atol=1e-6
            ):

                raise ValueError(
                    "Mobile trajectory starting state mismatch."
                )

        elif motion_type == "gripper":

            if not np.isclose(
                motion["widths"][0],
                self.current_width,
                atol=1e-6
            ):

                raise ValueError(
                    "Gripper trajectory starting state mismatch."
                )

        # Reset previous motion velocities
        self.reset_velocities()

        # Store new active trajectory
        self.motion = motion
        self.motion_start = self.get_time()

        self.publish_status(
            f"Executing: {motion['stage']}"
        )

    def interpolate_vector(
            self,
            elapsed,
            time,
            values):

        values = np.asarray(
            values,
            dtype=float
        )

        return np.array([
            np.interp(
                elapsed,
                time,
                values[:, i]
            )
            for i in range(values.shape[1])
        ])

    # ==========================================
    # STATIONARY ARM TARGET
    # ==========================================

    def target_callback(self, msg):

        if self.reject_if_busy():
            return

        try:

            # Target is expressed in base coordinates
            target = self.get_target(msg)

            self.publish_status(
                f"Arm target received: {target}"
            )

            motion = plan_arm_motion(
                "Move arm to target",
                self.current_q,
                target,
                gripper_rotation=self.current_q[-1]
            )

            self.start_motion(motion)

        except Exception as error:

            self.publish_status(
                f"Arm planning failed: {error}"
            )

    # ==========================================
    # MOBILE MANIPULATOR TARGET
    # ==========================================

    def mobile_target_callback(self, msg):

        if self.reject_if_busy():
            return

        try:

            # Target is expressed in world coordinates
            target = self.get_target(msg)

            self.publish_status(
                f"Mobile target received: {target}"
            )

            motion = plan_mobile_motion(
                stage="Move mobile manipulator",
                q_start=self.get_mobile_configuration(),
                target=target,
                base_bounds=self.base_bounds,
                gripper_rotation=self.current_q[-1],
                allow_base_motion=True
            )

            self.start_motion(motion)

        except Exception as error:

            self.publish_status(
                f"Mobile planning failed: {error}"
            )

    # ==========================================
    # INDEPENDENT CLAW CONTROL
    # ==========================================

    def gripper_callback(self, msg):

        if self.reject_if_busy():
            return

        command = msg.data.strip().lower()

        if command == "open":

            target_width = OPEN_WIDTH

        elif command == "close":

            target_width = CLOSED_WIDTH

        else:

            self.publish_status(
                "Invalid gripper command. Use open or close."
            )

            return

        try:

            motion = plan_gripper_motion(
                f"{command.capitalize()} gripper",
                self.current_width,
                target_width
            )

            self.start_motion(motion)

        except Exception as error:

            self.publish_status(
                f"Gripper planning failed: {error}"
            )

    # ==========================================
    # ADJUSTABLE CLAW WIDTH
    # ==========================================

    def gripper_width_callback(self, msg):

        if self.reject_if_busy():
            return

        try:

            target_width = float(msg.data)

            # Validate requested claw width
            width_to_joint_position(target_width)

            motion = plan_gripper_motion(
                "Adjust claw width",
                self.current_width,
                target_width
            )

            self.start_motion(motion)

        except Exception as error:

            self.publish_status(
                f"Invalid claw width: {error}"
            )

    # ==========================================
    # INDEPENDENT GRIPPER ROTATION
    # ==========================================

    def gripper_rotation_callback(self, msg):

        if self.reject_if_busy():
            return

        try:

            # Rotation is provided in radians
            rotation = float(msg.data)

            motion = plan_gripper_rotation(
                self.current_q,
                rotation,
                mobile=False
            )

            self.start_motion(motion)

        except Exception as error:

            self.publish_status(
                f"Gripper rotation failed: {error}"
            )

    # ==========================================
    # ARM COMMANDS
    # ==========================================

    def arm_callback(self, msg):

        command = msg.data.strip().lower()

        if command != "home":

            self.publish_status(
                "Invalid arm command. Use home."
            )

            return

        if self.reject_if_busy():
            return

        try:

            # Return arm home without moving base
            motion = plan_return_home(
                self.current_q,
                mobile=False
            )

            self.start_motion(motion)

        except Exception as error:

            self.publish_status(
                f"Arm home planning failed: {error}"
            )

    # ==========================================
    # COMPLETE ROBOT COMMANDS
    # ==========================================

    def robot_callback(self, msg):

        command = msg.data.strip().lower()

        # Stop simulated trajectory execution
        if command == "stop":

            self.stop_robot()

            return

        if command != "home":

            self.publish_status(
                "Invalid robot command. Use home or stop."
            )

            return

        if self.reject_if_busy():
            return

        try:

            # Return mobile base and arm home
            motion = plan_return_home(
                self.get_mobile_configuration(),
                mobile=True
            )

            self.start_motion(motion)

        except Exception as error:

            self.publish_status(
                f"Robot home planning failed: {error}"
            )

    # ==========================================
    # STOP SIMULATED ROBOT
    # ==========================================

    def stop_robot(self):

        # Cancel active trajectory
        self.motion = None
        self.motion_start = None

        # Cancel autonomous sequence
        self.sequence = []
        self.sequence_index = 0
        self.sequence_active = False

        # Reset simulated velocities
        self.reset_velocities()

        # Immediately publish zero velocity
        self.publish_wheel_velocities()
        self.publish_base_velocity()

        self.publish_status(
            "Simulated robot movement stopped."
        )

    # ==========================================
    # AUTONOMOUS PICK-AND-PLACE
    # ==========================================

    def pick_and_place_callback(self, msg):

        if self.reject_if_busy():
            return

        try:

            target = self.get_target(msg)

            # Read configurable planning parameters
            mobile = self.get_parameter(
                "mobile_pick_and_place"
            ).value

            object_width = self.get_parameter(
                "object_width"
            ).value

            rotation = self.get_parameter(
                "gripper_rotation"
            ).value

            delivery_position = np.asarray(
                self.get_parameter(
                    "delivery_position"
                ).value,
                dtype=float
            )

            return_home = self.get_parameter(
                "return_home"
            ).value

            if mobile:

                q_initial = (
                    self.get_mobile_configuration()
                )

            else:

                q_initial = self.current_q.copy()

            self.publish_status(
                f"Pick-and-place requested: {target}"
            )

            # Plan complete sequence before movement
            sequence = plan_pick_and_place(
                object_position=target,
                delivery_position=delivery_position,
                q_initial=q_initial,
                initial_width=self.current_width,
                object_width=object_width,
                gripper_rotation=rotation,
                mobile=mobile,
                base_bounds=self.base_bounds,
                return_home=return_home
            )

            # Store complete planned sequence
            self.sequence = sequence
            self.sequence_index = 0
            self.sequence_active = True

            total_duration = sum(
                motion["time"][-1]
                for motion in sequence
            )

            self.publish_status(
                f"Planning successful. "
                f"{len(sequence)} stages. "
                f"Planned duration: "
                f"{total_duration:.3f} seconds."
            )

            self.execute_next_stage()

        except Exception as error:

            self.stop_robot()

            self.publish_status(
                f"Pick-and-place planning failed: {error}"
            )

    # ==========================================
    # EXECUTE NEXT AUTONOMOUS STAGE
    # ==========================================

    def execute_next_stage(self):

        # Check whether sequence is complete
        if self.sequence_index >= len(self.sequence):

            self.sequence_active = False
            self.sequence = []
            self.sequence_index = 0

            self.reset_velocities()

            self.publish_status(
                "Pick-and-place sequence completed."
            )

            return

        # Retrieve next planned movement
        stage = self.sequence[
            self.sequence_index
        ]

        self.publish_status(
            f"Stage {self.sequence_index + 1}/"
            f"{len(self.sequence)}: "
            f"{stage['stage']}"
        )

        try:

            self.start_motion(stage)

            self.sequence_index += 1

        except Exception as error:

            self.stop_robot()

            self.publish_status(
                f"Sequence aborted: {error}"
            )

    # ==========================================
    # UPDATE ARM TRAJECTORY
    # ==========================================

    def update_arm_motion(
            self,
            motion,
            elapsed):

        time = motion["time"]

        # Interpolate arm joint positions
        self.current_q = self.interpolate_vector(
            elapsed,
            time,
            motion["positions"]
        )

        # Interpolate arm joint velocities
        self.arm_velocities = self.interpolate_vector(
            elapsed,
            time,
            motion["velocities"]
        )

        # Base remains stationary
        self.wheel_velocities = np.zeros(3)
        self.base_velocity = np.zeros(3)

        # Claw remains stationary
        self.finger_velocity = 0.0

    # ==========================================
    # UPDATE MOBILE TRAJECTORY
    # ==========================================

    def update_mobile_motion(
            self,
            motion,
            elapsed):

        time = motion["time"]

        # Interpolate complete mobile configuration
        configuration = self.interpolate_vector(
            elapsed,
            time,
            motion["positions"]
        )

        # Extract base configuration
        self.current_base = configuration[:3].copy()

        # Extract arm configuration
        self.current_q = configuration[3:].copy()

        # Interpolate complete configuration velocities
        velocities = self.interpolate_vector(
            elapsed,
            time,
            motion["velocities"]
        )

        # Extract arm velocities
        self.arm_velocities = velocities[3:].copy()

        # Interpolate individual wheel velocities
        self.wheel_velocities = self.interpolate_vector(
            elapsed,
            time,
            motion["wheel_velocities"]
        )

        # Calculate body-frame base velocity
        self.base_velocity = base_forward_kinematics(
            self.wheel_velocities
        )

        # Claw remains stationary
        self.finger_velocity = 0.0

    # ==========================================
    # UPDATE CLAW TRAJECTORY
    # ==========================================

    def update_gripper_motion(
            self,
            motion,
            elapsed):

        time = motion["time"]

        # Interpolate claw opening width
        self.current_width = float(
            np.interp(
                elapsed,
                time,
                motion["widths"]
            )
        )

        # Interpolate finger velocity
        self.finger_velocity = float(
            np.interp(
                elapsed,
                time,
                motion["velocities"]
            )
        )

        # Arm and base remain stationary
        self.arm_velocities = np.zeros(DOF)
        self.wheel_velocities = np.zeros(3)
        self.base_velocity = np.zeros(3)

    # ==========================================
    # COMPLETE ACTIVE MOTION
    # ==========================================

    def complete_motion(self):

        stage = self.motion["stage"]

        self.motion = None
        self.motion_start = None

        self.reset_velocities()

        self.publish_status(
            f"Completed: {stage}"
        )

        # Advance autonomous sequence
        if self.sequence_active:

            self.execute_next_stage()

    # ==========================================
    # MAIN ROBOT UPDATE
    # ==========================================

    def update_robot(self):

        now = self.get_time()

        dt = now - self.last_update_time

        self.last_update_time = now

        # Handle ROS clock discontinuities
        if dt < 0:

            self.stop_robot()

            self.publish_status(
                "ROS clock moved backward."
            )

            return

        previous_wheel_velocities = (
            self.wheel_velocities.copy()
        )

        try:

            if self.motion is not None:

                motion = self.motion

                elapsed = max(
                    0.0,
                    now - self.motion_start
                )

                duration = motion["time"][-1]

                elapsed = min(
                    elapsed,
                    duration
                )

                # Update active movement
                if motion["type"] == "arm":

                    self.update_arm_motion(
                        motion,
                        elapsed
                    )

                elif motion["type"] == "mobile":

                    self.update_mobile_motion(
                        motion,
                        elapsed
                    )

                elif motion["type"] == "gripper":

                    self.update_gripper_motion(
                        motion,
                        elapsed
                    )

                else:

                    raise ValueError(
                        "Unknown motion type."
                    )

                # Integrate wheel rotation for visualization
                self.wheel_positions += (
                    0.5
                    * (
                        previous_wheel_velocities
                        + self.wheel_velocities
                    )
                    * dt
                )

                # Check trajectory completion
                if elapsed >= duration:

                    self.complete_motion()

            else:

                self.reset_velocities()

            # Publish current simulated robot state
            self.publish_joint_states()
            self.publish_wheel_velocities()
            self.publish_base_velocity()
            self.publish_odometry()
            self.publish_end_effector_position()

        except Exception as error:

            self.stop_robot()

            self.publish_status(
                f"Execution failed: {error}"
            )

    # ==========================================
    # PUBLISH JOINT STATES
    # ==========================================

    def publish_joint_states(self):

        msg = JointState()

        msg.header.stamp = (
            self.get_clock().now().to_msg()
        )

        # Convert claw width to finger displacement
        finger_position = width_to_joint_position(
            self.current_width
        )

        # Combine arm, claw and wheel joints
        msg.name = (
            self.joint_names
            + self.wheel_names
        )

        msg.position = (
            self.current_q.tolist()
            + [float(finger_position)]
            + self.wheel_positions.tolist()
        )

        msg.velocity = (
            self.arm_velocities.tolist()
            + [float(self.finger_velocity)]
            + self.wheel_velocities.tolist()
        )

        self.joint_publisher.publish(msg)

    # ==========================================
    # PUBLISH WHEEL VELOCITIES
    # ==========================================

    def publish_wheel_velocities(self):

        msg = Float64MultiArray()

        msg.data = (
            self.wheel_velocities.tolist()
        )

        self.wheel_publisher.publish(msg)

    # ==========================================
    # PUBLISH BASE VELOCITY
    # ==========================================

    def publish_base_velocity(self):

        msg = Twist()

        # Body-frame omnidirectional velocity
        msg.linear.x = float(
            self.base_velocity[0]
        )

        msg.linear.y = float(
            self.base_velocity[1]
        )

        msg.linear.z = 0.0

        msg.angular.x = 0.0
        msg.angular.y = 0.0

        msg.angular.z = float(
            self.base_velocity[2]
        )

        self.velocity_publisher.publish(msg)

    # ==========================================
    # PUBLISH SIMULATED ODOMETRY
    # ==========================================

    def publish_odometry(self):

        msg = Odometry()

        msg.header.stamp = (
            self.get_clock().now().to_msg()
        )

        msg.header.frame_id = "odom"
        msg.child_frame_id = "base_link"

        x, y, heading = self.current_base

        # Base position
        msg.pose.pose.position.x = float(x)
        msg.pose.pose.position.y = float(y)
        msg.pose.pose.position.z = 0.0

        # Convert planar heading to quaternion
        msg.pose.pose.orientation.x = 0.0
        msg.pose.pose.orientation.y = 0.0

        msg.pose.pose.orientation.z = float(
            np.sin(heading / 2)
        )

        msg.pose.pose.orientation.w = float(
            np.cos(heading / 2)
        )

        # Body-frame linear velocity
        msg.twist.twist.linear.x = float(
            self.base_velocity[0]
        )

        msg.twist.twist.linear.y = float(
            self.base_velocity[1]
        )

        # Body-frame angular velocity
        msg.twist.twist.angular.z = float(
            self.base_velocity[2]
        )

        self.odom_publisher.publish(msg)

    # ==========================================
    # PUBLISH END-EFFECTOR POSITION
    # ==========================================

    def publish_end_effector_position(self):

        position = mobile_end_effector_position(
            self.current_base,
            self.current_q
        )

        msg = Point()

        msg.x = float(position[0])
        msg.y = float(position[1])
        msg.z = float(position[2])

        self.position_publisher.publish(msg)


# ==========================================
# MAIN ROS2 FUNCTION
# ==========================================

def main(args=None):

    rclpy.init(args=args)

    node = ArmControlNode()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        if rclpy.ok():

            node.stop_robot()

        node.destroy_node()

        if rclpy.ok():

            rclpy.shutdown()


if __name__ == "__main__":

    main()
