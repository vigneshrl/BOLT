"""BOLT on the real robot: ros2 launch bolt_ros g1_sonic.launch.py [config:=/path/to/g1_sonic.yaml]"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default = os.path.join(get_package_share_directory("bolt_ros"), "config", "g1_sonic.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("config", default_value=default),
        Node(package="bolt_ros", executable="bolt_node", name="bolt", output="screen",
             parameters=[{"config": LaunchConfiguration("config")}]),
    ])
