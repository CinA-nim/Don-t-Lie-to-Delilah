import time
import numpy as np
import rclpy
import yaml

from pathlib import Path
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

from control.trajectory import generate_trajectory
from kinematics.forward_kinematics import within_joint_limits


CONFIG = yaml.safe_load(
    (Path(__file__).parent /
     "config/hardware_parameters.yaml").read_text()
)


class RobotControl(Node):

    def __init__(self):
        super().__init__("delilah_simple")

        self.state = None
        self.last_feedback = 0.0
        self.last_command = None

        self.signs = np.array(CONFIG["joints"]["signs"])
        self.offsets = np.array(CONFIG["joints"]["offsets_deg"])
        self.limits = np.array(CONFIG["joints"]["limits_deg"])

        self.safety = CONFIG["safety"]
        self.tracking = self.safety["tracking_tolerance_deg"]
        self.final_tolerance = self.safety["final_tolerance_deg"]
        self.max_step = self.safety["max_joint_step_deg"]
        self.max_velocity = self.safety["max_joint_velocity_deg"]

        self.publisher = self.create_publisher(
            Float64MultiArray,
            CONFIG["ros"]["arm_command_topic"],
            10
        )

        self.subscription = self.create_subscription(
            Float64MultiArray,
            CONFIG["ros"]["arm_state_topic"],
            self.feedback_callback,
            10
        )

    def feedback_callback(self, msg):
        state = np.asarray(msg.data, dtype=float)

        if state.shape == (6,) and np.all(np.isfinite(state)):
            self.state = state
            self.last_feedback = time.monotonic()

    def wait(self, seconds):
        end = time.monotonic() + seconds

        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.02)

    def feedback(self):
        self.wait(0.1)

        if not rclpy.ok():
            raise RuntimeError("ROS shutdown")

        if self.state is None:
            raise RuntimeError("No robot feedback")

        timeout = CONFIG["ros"]["feedback_timeout"]

        if time.monotonic() - self.last_feedback > timeout:
            raise RuntimeError("Robot feedback lost")

        return self.state.copy()

    def joint_angles(self):
        state = self.feedback()

        return np.radians(
            state[:5] * self.signs + self.offsets
        )

    def gripper(self):
        return float(self.feedback()[5])

    def hardware_angles(self, q):
        return (
            np.degrees(q) - self.offsets
        ) / self.signs

    def validate(self, q):
        angles = self.hardware_angles(q)

        if not within_joint_limits(q):
            raise RuntimeError("Model joint limit exceeded")

        if np.any(angles < self.limits[:, 0] + 2):
            raise RuntimeError("Lower joint limit exceeded")

        if np.any(angles > self.limits[:, 1] - 2):
            raise RuntimeError("Upper joint limit exceeded")

    def check_permission(self):
        if not CONFIG["robot"]["allow_motion"]:
            raise RuntimeError("Physical motion disabled")

        if not CONFIG["joints"]["mapping_verified"]:
            raise RuntimeError("Joint mapping not verified")

        if self.publisher.get_subscription_count() != 1:
            raise RuntimeError("Robot driver unavailable")

    def hold(self):
        if not rclpy.ok():
            return

        try:
            state = self.feedback()

            if self.publisher.get_subscription_count() == 1:
                msg = Float64MultiArray()
                msg.data = state.tolist()
                self.publisher.publish(msg)
                self.wait(0.2)

        except RuntimeError:
            print("Unable to send hold command. Use physical cutoff.")

    def publish(self, q, gripper):
        self.check_permission()
        self.validate(q)

        state = self.feedback()
        angles = self.hardware_angles(q)

        error = np.max(np.abs(angles - state[:5]))

        if error > self.tracking:
            raise RuntimeError(
                f"Arm tracking error: {error:.2f} degrees"
            )

        if self.last_command is not None:
            step = np.max(
                np.abs(angles - self.last_command[:5])
            )

            if step > self.max_step + 1e-6:
                raise RuntimeError("Command step exceeded")

        if not np.isfinite(gripper) or not 0 <= gripper <= 100:
            raise RuntimeError("Invalid gripper position")

        if abs(gripper - state[5]) > 2:
            raise RuntimeError("Gripper tracking error")

        command = np.append(angles, gripper)

        msg = Float64MultiArray()
        msg.data = command.tolist()

        self.publisher.publish(msg)
        self.last_command = command.copy()

    def settle(self, target):
        end = (
            time.monotonic()
            + self.safety["settling_timeout"]
        )

        target_deg = self.hardware_angles(target)

        while time.monotonic() < end:
            state = self.feedback()

            error = np.max(
                np.abs(target_deg - state[:5])
            )

            if error <= self.final_tolerance:
                print(f"Target reached: error {error:.2f} deg")
                return

        raise RuntimeError("Target position not reached")

    def move(self, target):
        self.check_permission()

        start = self.joint_angles()
        gripper = self.gripper()
        self.last_command = None

        trajectory = generate_trajectory(
            start,
            target,
            duration=3.0,
            dt=0.1,
            max_velocity_deg=self.max_velocity
        )

        for q in trajectory["position"]:
            self.validate(q)

        try:
            for q in trajectory["position"]:
                self.publish(q, gripper)
                self.wait(0.1)

            self.settle(target)

        except (RuntimeError, KeyboardInterrupt):
            self.hold()
            raise

    def set_gripper(self, target):
        self.check_permission()

        q = self.joint_angles()
        start = self.gripper()
        self.last_command = None

        steps = int(np.ceil(abs(target - start))) + 1

        try:
            for value in np.linspace(start, target, steps):
                self.publish(q, float(value))
                self.wait(0.2)

            if abs(self.gripper() - target) > 2:
                raise RuntimeError("Gripper target not reached")

        except (RuntimeError, KeyboardInterrupt):
            self.hold()
            raise

    def open_gripper(self):
        self.set_gripper(
            CONFIG["gripper"]["open_percent"]
        )

    def close_gripper(self):
        self.set_gripper(
            CONFIG["gripper"]["closed_percent"]
        )