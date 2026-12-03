import rclpy

from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster


class OdomTFBroadcaster(Node):

    def __init__(self):

        super().__init__("odom_tf_broadcaster")

        # Initialize TF broadcaster
        self.tf_broadcaster = TransformBroadcaster(self)

        # Subscribe to existing robot odometry
        self.odom_subscription = self.create_subscription(
            Odometry,
            "/odom",
            self.odom_callback,
            10
        )

        self.get_logger().info(
            "Odometry TF broadcaster started."
        )

    def odom_callback(self, msg):

        # Create transformation
        transform = TransformStamped()

        # Preserve odometry timestamp and frames
        transform.header = msg.header
        transform.child_frame_id = msg.child_frame_id

        # Base position
        transform.transform.translation.x = (
            msg.pose.pose.position.x
        )

        transform.transform.translation.y = (
            msg.pose.pose.position.y
        )

        transform.transform.translation.z = (
            msg.pose.pose.position.z
        )

        # Base orientation
        transform.transform.rotation = (
            msg.pose.pose.orientation
        )

        # Broadcast base transformation
        self.tf_broadcaster.sendTransform(transform)


def main(args=None):

    rclpy.init(args=args)

    node = OdomTFBroadcaster()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        node.destroy_node()

        if rclpy.ok():

            rclpy.shutdown()


if __name__ == "__main__":

    main()