
import os
import xacro

from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():

    # Locate the robot description package
    package_path = get_package_share_directory('robot_description')

    # Locate the Xacro file
    xacro_file = os.path.join(
        package_path, 'urdf', 'robot.urdf.xacro'
    )

    # Convert Xacro into URDF
    robot_description = xacro.process_file(xacro_file).toxml()

    # Publish robot transformations
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{
            'robot_description': robot_description
        }],
        output='screen'
    )

    # Create joint control sliders
    joint_state_publisher = Node(
        package='joint_state_publisher_gui',
        executable='joint_state_publisher_gui',
        parameters=[{
            'robot_description': robot_description
        }],
        output='screen'
    )

    # Launch RViz2
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        output='screen'
    )

    # Start all three nodes
    return LaunchDescription([
        robot_state_publisher,
        joint_state_publisher,
        rviz
    ])
