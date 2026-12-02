"""
mapping.launch.py - build a 2D map with the LiDAR (slam_toolbox).

Needs running first, each in its own terminal:
    1. ros2 launch ucsd_robocar_actuator2_pkg vesc_odom.launch.py topic_name:=ackermann_cmd
    2. ros2 launch /home/projects/final_project/fusion/fusion.launch.py gps:=false global_ekf:=false
    3. ros2 launch ucsd_robocar_sensor2_pkg lidar_ld06.launch.py
Then:
    ros2 launch /home/projects/final_project/fusion/mapping.launch.py
Drive slowly around the space, then save:
    python3 /home/projects/final_project/fusion/save_map.py
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource

HERE = os.path.dirname(os.path.realpath(__file__))
SLAM_CONFIG = os.path.join(HERE, 'config', 'slam.yaml')
SCAN_FILTER = os.path.join(HERE, 'scan_filter.py')

# LiDAR directions that see the car itself, as start,end pairs in degrees
# (counter-clockwise, 0 = ahead, +90 = left, 180 = behind).
# Measured 2026-12-01 with self_hits.py: camera post 171-189, GPS antenna 160-166, +2 deg margin.
BLOCKED_ARCS = '[158.0, 191.0]'


def generate_launch_description():
    # The package's own launch file handles starting the node correctly
    # (in ROS 2 Jazzy slam_toolbox is a lifecycle node that must be activated).
    slam_launch = os.path.join(get_package_share_directory('slam_toolbox'),
                               'launch', 'online_async_launch.py')
    return LaunchDescription([
        ExecuteProcess(
            cmd=['python3', SCAN_FILTER, '--ros-args',
                 '-r', '__node:=scan_filter',
                 # angles hidden from mapping, 0 = ahead, 180 = behind (self_hits.py finds them)
                 '-p', 'blocked_arcs_deg:=' + BLOCKED_ARCS],
            output='screen', name='scan_filter'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(slam_launch),
            launch_arguments={'slam_params_file': SLAM_CONFIG,
                              'use_sim_time': 'false'}.items()),
    ])
