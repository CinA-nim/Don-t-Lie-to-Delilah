
import numpy as np
import rclpy

from rclpy.node import Node
from sensor_msgs.msg import JointState
from geometry_msgs.msg import Point
from std_msgs.msg import String

from arm_control.pick_and_place import plan_pick_and_place
from arm_control.inverse_kinematics import inverse_kinematics
from arm_control.jacobian import end_effector_position
from arm_control.trajectory import generate_trajectory
from arm_control.gripper import (
    generate_gripper_trajectory,
    width_to_joint_position,
    OPEN_WIDTH,
    CLOSED_WIDTH
)


class ArmControlNode(Node):

    def __init__(self):

        super().__init__("arm_control_node")

        # Robot joint names
        self.joint_names = [
            "joint_2",
            "joint_3",
            "joint_4",
            "joint_5",
            "joint_6",
            "left_finger_joint"
        ]

        # Initial robot configuration
        self.current_q = np.zeros(5)
        self.current_width = OPEN_WIDTH

        # Trajectory storage
        self.motion = None
        self.gripper_motion = None
        self.motion_start = None
        self.gripper_start = None

        # Autonomous sequence storage
        self.sequence = []
        self.sequence_active = False
        self.sequence_index = 0

        # Publish robot joint positions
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

        # Receive target coordinates
        self.target_subscription = self.create_subscription(
            Point,
            "/target_position",
            self.target_callback,
            10
        )

        # Receive gripper commands
        self.gripper_subscription = self.create_subscription(
            String,
            "/gripper_command",
            self.gripper_callback,
            10
        )

        # Receive home command
        self.home_subscription = self.create_subscription(
            String,
            "/arm_command",
            self.arm_callback,
            10
        )

        # Receive autonomous pick-and-place requests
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
            "Delilah arm controller started."
        )

        self.get_logger().info(
            "Waiting for target coordinates."
        )

    def publish_status(self, status):

        # Publish status message
        msg = String()
        msg.data = status

        self.status_publisher.publish(msg)
        self.get_logger().info(status)

    def get_time(self):

        # Current ROS time in seconds
        return self.get_clock().now().nanoseconds / 1e9

    def is_busy(self):

        # Check for active movement
        return (
            self.motion is not None
            or self.gripper_motion is not None
            or self.sequence_active
        )

    def target_callback(self, msg):

        # Reject commands during movement
        if self.is_busy():
            self.publish_status("Robot busy.")
            return

        # Receive Cartesian target
        target = np.array([
            msg.x,
            msg.y,
            msg.z
        ])

        # Validate coordinates
        if not np.all(np.isfinite(target)):
            self.publish_status("Invalid target coordinates.")
            return

        self.get_logger().info(
            f"Received target: {target}"
        )

        # Calculate inverse kinematics
        q_target, success, error = inverse_kinematics(
            target,
            self.current_q
        )

        # Reject unsuccessful solutions
        if not success:

            self.publish_status(
                f"IK failed. Error: {error:.6f} m"
            )

            return

        self.get_logger().info(
            f"Joint angles: {np.rad2deg(q_target)}"
        )

        # Start arm movement
        self.start_motion(q_target)

    def start_motion(self, q_target):

        # Generate joint trajectory
        time, positions, velocities, accelerations = (
            generate_trajectory(
                self.current_q,
                q_target,
                duration=3.0,
                steps=150
            )
        )

        # Store active trajectory
        self.motion = (time, positions)
        self.motion_start = self.get_time()

        self.publish_status("Arm moving.")

    def gripper_callback(self, msg):

        # Reject commands during movement
        if self.is_busy():
            self.publish_status("Robot busy.")
            return

        command = msg.data.strip().lower()

        # Select requested gripper width
        if command == "open":

            target_width = OPEN_WIDTH

        elif command == "close":

            target_width = CLOSED_WIDTH

        else:

            self.publish_status(
                "Invalid gripper command."
            )

            return

        # Generate gripper trajectory
        time, positions, velocities, widths = (
            generate_gripper_trajectory(
                self.current_width,
                target_width,
                duration=1.0,
                steps=50
            )
        )

        # Store active gripper trajectory
        self.gripper_motion = (time, widths)
        self.gripper_start = self.get_time()

        self.publish_status(
            f"Gripper command: {command}"
        )

    def arm_callback(self, msg):

        command = msg.data.strip().lower()

        # Validate arm command
        if command != "home":
            self.publish_status("Invalid arm command.")
            return

        if self.is_busy():
            self.publish_status("Robot busy.")
            return

        # Return rotational joints to zero
        self.start_motion(np.zeros(5))

    def pick_and_place_callback(self, msg):

        # Reject requests during movement
        if self.is_busy():
            self.publish_status("Robot busy.")
            return

        # Receive object coordinates
        target = np.array([
            msg.x,
            msg.y,
            msg.z
        ])

        # Validate object coordinates
        if not np.all(np.isfinite(target)):
            self.publish_status("Invalid object coordinates.")
            return

        self.publish_status(
            f"Pick-and-place requested: {target}"
        )

        try:

            # Plan complete pick-and-place operation
            sequence = plan_pick_and_place(
                object_position=target,
                q_initial=self.current_q,
                initial_width=self.current_width
            )

        except (ValueError, RuntimeError) as error:

            self.publish_status(
                f"Planning failed: {error}"
            )

            return

        # Store planned sequence
        self.sequence = sequence
        self.sequence_index = 0
        self.sequence_active = True

        self.publish_status(
            "Pick-and-place planning successful."
        )

        # Start first stage
        self.execute_next_stage()

    def execute_next_stage(self):

        # Check if sequence is complete
        if self.sequence_index >= len(self.sequence):

            self.sequence_active = False
            self.sequence = []
            self.sequence_index = 0

            self.publish_status(
                "Pick-and-place sequence completed."
            )

            return

        # Retrieve next movement
        stage = self.sequence[self.sequence_index]

        self.publish_status(
            f"Stage {self.sequence_index + 1}: "
            f"{stage['stage']}"
        )

        # Execute arm trajectory
        if stage["type"] == "arm":

            self.motion = (
                stage["time"],
                stage["positions"]
            )

            self.motion_start = self.get_time()

        # Execute gripper trajectory
        elif stage["type"] == "gripper":

            self.gripper_motion = (
                stage["time"],
                stage["widths"]
            )

            self.gripper_start = self.get_time()

        else:

            # Abort invalid sequence
            self.sequence_active = False
            self.sequence = []
            self.sequence_index = 0

            self.publish_status(
                "Invalid movement stage. Sequence aborted."
            )

            return

        # Advance sequence index
        self.sequence_index += 1

    def update_robot(self):

        now = self.get_time()

        # Update arm trajectory
        if self.motion is not None:

            time, positions = self.motion

            elapsed = now - self.motion_start

            # Interpolate joint positions
            self.current_q = np.array([
                np.interp(
                    elapsed,
                    time,
                    positions[:, i]
                )
                for i in range(5)
            ])

            # Check if arm movement is complete
            if elapsed >= time[-1]:

                self.current_q = positions[-1].copy()

                self.motion = None
                self.motion_start = None

                # Calculate final Cartesian position
                position = end_effector_position(
                    self.current_q
                )

                self.publish_status(
                    f"Arm movement completed: {position}"
                )

        # Update gripper trajectory
        if self.gripper_motion is not None:

            time, widths = self.gripper_motion

            elapsed = now - self.gripper_start

            # Interpolate gripper width
            self.current_width = float(
                np.interp(
                    elapsed,
                    time,
                    widths
                )
            )

            # Check if gripper movement is complete
            if elapsed >= time[-1]:

                self.current_width = float(widths[-1])

                self.gripper_motion = None
                self.gripper_start = None

                self.publish_status(
                    "Gripper movement completed."
                )

        # Advance autonomous sequence
        if (
            self.sequence_active
            and self.motion is None
            and self.gripper_motion is None
        ):

            self.execute_next_stage()

        # Publish current robot configuration
        self.publish_joint_states()

    def publish_joint_states(self):

        msg = JointState()

        # Set message timestamp
        msg.header.stamp = self.get_clock().now().to_msg()

        # Set robot joint names
        msg.name = self.joint_names

        # Convert width to finger displacement
        finger_position = width_to_joint_position(
            self.current_width
        )

        # Combine arm and gripper positions
        msg.position = (
            self.current_q.tolist()
            + [float(finger_position)]
        )

        # Publish joint positions
        self.joint_publisher.publish(msg)


def main(args=None):

    # Initialize ROS 2
    rclpy.init(args=args)

    node = ArmControlNode()

    try:

        # Run arm controller
        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        # Shut down controller
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":

    main()

