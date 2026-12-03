import os
import xacro

from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():

    # Locate robot description package
    package_path = get_package_share_directory(
        "robot_description"
    )

    # Locate robot Xacro file
    xacro_file = os.path.join(
        package_path,
        "urdf",
        "robot.urdf.xacro"
    )

    # Generate robot description
    robot_description = xacro.process_file(
        xacro_file
    ).toxml()

    # Publish robot transformations
    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[
            {"robot_description": robot_description}
        ],
        output="screen"
    )

    # Start automatic arm controller
    arm_controller = Node(
        package="arm_control",
        executable="arm_control_node",
        output="screen"
    )

    # Start odometry TF broadcaster
    odom_tf_broadcaster = Node(
        package="arm_control",
        executable="odom_tf_broadcaster",
        name="odom_tf_broadcaster",
        output="screen"
    )

    # Start RViz2 with odom as the fixed frame
    rviz = Node(
        package="rviz2",
        executable="rviz2",
        output="screen",
        arguments=["-f", "odom"]
    )

    # Launch all four nodes
    return LaunchDescription([
        robot_state_publisher,
        arm_controller,
        odom_tf_broadcaster,
        rviz
    ])