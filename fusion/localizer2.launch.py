"""
localizer2.launch.py - localizer 2 ("filter 2"): build a 2D map with the LiDAR
(slam_toolbox), and keep the car's position on it with the map filter.
(Called mapping.launch.py up to v35.)

Normally started by godspeed.launch.py:
    ros2 launch /home/projects/final_project/fusion/godspeed.launch.py localizer2:=true
It needs the fusion (odom -> base_link), the LiDAR and scan_filter.py (/scan_filtered)
running, which godspeed.launch.py starts. The outdoor GPS filter (global_ekf:=true) must be
off with localizer2: both would publish map -> odom.

What runs (map_filter:=true, the default since v34):
    slam_toolbox       scan matching and the map. It does NOT publish map -> odom itself
    slam_pose_relay    its position with a stated uncertainty (large in the open)
    ekf_map            the map filter: SLAM + wheels + gyro (imu:=true) + GPS when usable.
                       Publishes map -> odom and /odometry/map
    gps_to_map         lets GPS in by itself when its fix is good (see gps_to_map.py)
    GPS driver         started here if the receiver is plugged in (gps_port exists),
                       unless gps:=false
Settings: config/map_filter.yaml.

map_filter:=false gives the behaviour up to v33: slam_toolbox alone sets map -> odom.

Drive slowly around the space, then save:
    python3 /home/projects/final_project/fusion/save_map.py
"""
import importlib.util
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess,
                            IncludeLaunchDescription, OpaqueFunction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.realpath(__file__))
SLAM_CONFIG = os.path.join(HERE, 'config', 'slam.yaml')
MAP_CONFIG = os.path.join(HERE, 'config', 'map_filter.yaml')
SLAM_NO_TF = '/tmp/team3_slam_map_filter.yaml'


def fusion_launch():
    """fusion.launch.py as a module: the gyroscope's filter settings live there."""
    spec = importlib.util.spec_from_file_location(
        'team3_fusion_launch', os.path.join(HERE, 'fusion.launch.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def slam_without_tf():
    """config/slam.yaml with slam_toolbox's own map -> odom switched off -> a temporary file."""
    with open(SLAM_CONFIG) as f:
        cfg = yaml.safe_load(f)
    cfg['slam_toolbox']['ros__parameters']['transform_publish_period'] = 0.0
    with open(SLAM_NO_TF, 'w') as f:
        yaml.safe_dump(cfg, f)
    return SLAM_NO_TF


def start_gps_driver(gps, global_ekf, port):
    """The GPS driver is started here when asked for, or by itself when the receiver is there."""
    if global_ekf == 'true' or gps == 'false':
        return False                  # the outdoor filter's launch owns it, or it was switched off
    return gps == 'true' or os.path.exists(port)


def setup(context):
    cfg = {k: LaunchConfiguration(k).perform(context)
           for k in ('map_filter', 'imu', 'gps', 'global_ekf', 'gps_port', 'gps_baud')}
    slam_launch = os.path.join(get_package_share_directory('slam_toolbox'),
                               'launch', 'online_async_launch.py')

    def slam(params):
        # The package's own launch file handles starting the node correctly
        # (in ROS 2 Jazzy slam_toolbox is a lifecycle node that must be activated).
        return IncludeLaunchDescription(
            PythonLaunchDescriptionSource(slam_launch),
            launch_arguments={'slam_params_file': params, 'use_sim_time': 'false'}.items())

    if cfg['map_filter'] != 'true':
        return [slam(SLAM_CONFIG)]

    gyro = dict(fusion_launch().EKF_GLOBAL_IMU) if cfg['imu'] == 'true' else {}
    actions = [
        slam(slam_without_tf()),
        ExecuteProcess(
            cmd=['python3', os.path.join(HERE, 'slam_pose_relay.py'), '--ros-args',
                 '-r', '__node:=slam_pose_relay', '--params-file', MAP_CONFIG],
            output='screen', name='slam_pose_relay'),
        Node(package='robot_localization', executable='ekf_node', name='ekf_map',
             output='screen', parameters=[MAP_CONFIG, gyro] if gyro else [MAP_CONFIG],
             remappings=[('odometry/filtered', '/odometry/map')]),
        ExecuteProcess(
            cmd=['python3', os.path.join(HERE, 'gps_to_map.py'), '--ros-args',
                 '-r', '__node:=gps_to_map', '--params-file', MAP_CONFIG],
            output='screen', name='gps_to_map'),
    ]
    if start_gps_driver(cfg['gps'], cfg['global_ekf'], cfg['gps_port']):
        actions.append(Node(
            package='nmea_navsat_driver', executable='nmea_serial_driver',
            name='nmea_navsat_driver', output='screen',
            parameters=[{'port': cfg['gps_port'], 'baud': int(cfg['gps_baud']), 'frame_id': 'gps'}]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('map_filter', default_value='true'),
        DeclareLaunchArgument('imu', default_value='false'),
        DeclareLaunchArgument('gps', default_value='auto'),
        DeclareLaunchArgument('global_ekf', default_value='false'),
        DeclareLaunchArgument('gps_port', default_value='/dev/gps'),
        DeclareLaunchArgument('gps_baud', default_value='115200'),
        OpaqueFunction(function=setup),
    ])
