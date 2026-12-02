"""
fusion.launch.py - localisation for the team03 car.

Starts: static transforms for the sensors, the GPS driver (optional),
fusion_helpers, ekf_local, ekf_global and navsat_transform.

Run the VESC stack first, in another window:
    ros2 launch ucsd_robocar_actuator2_pkg vesc_odom.launch.py topic_name:=ackermann_cmd
Then:
    ros2 launch /home/projects/final_project/fusion/fusion.launch.py
Options:
    gps:=false            don't start the GPS driver (if another launch already runs it)
    gps_port:=/dev/gps    gps_baud:=115200
    laser_frame:=laser    frame_id the LiDAR driver stamps on /scan
    camera_frame:=oak     root frame of the OAK-D driver (to be confirmed when the camera driver runs)
    global_ekf:=false     don't start ekf_global / navsat_transform (use this while
                          slam_toolbox is mapping: both would publish map -> odom)
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import PythonExpression
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

HERE = os.path.dirname(os.path.realpath(__file__))
CONFIG = os.path.join(HERE, 'config', 'fusion.yaml')
HELPER = os.path.join(HERE, 'fusion_helpers.py')

# ---------------------------------------------------------------------------
# Sensor positions relative to base_link, in metres and radians.
# base_link = centre of the REAR AXLE, at ground level.
#   x = forward, y = left, z = up
#   yaw = rotation to the left, pitch = tilt DOWNWARD (nose down is positive)
# Measured on the car on 2026-12-01.
# ---------------------------------------------------------------------------
SENSOR_MOUNTS = {
    # name   : (x,     y,     z,     yaw, pitch)
    'gps':     (0.186, 0.050, 0.135, 0.0, 0.0),     # antenna centre, 5 cm left of centre
    'laser':   (0.395, 0.000, 0.145, 0.0, 0.0),     # LiDAR centre, 0 deg = forward (box test)
    'camera':  (0.320, 0.000, 0.250, 0.0, 0.157),   # OAK-D Lite middle lens, ~9 deg down
}


def static_tf(name, child_frame, x, y, z, yaw, pitch):
    return Node(
        package='tf2_ros', executable='static_transform_publisher',
        name=f'tf_base_link_to_{name}',
        arguments=['--x', str(x), '--y', str(y), '--z', str(z),
                   '--yaw', str(yaw), '--pitch', str(pitch), '--roll', '0',
                   '--frame-id', 'base_link', '--child-frame-id', child_frame],
    )


def generate_launch_description():
    gps = LaunchConfiguration('gps')
    gps_port = LaunchConfiguration('gps_port')
    gps_baud = LaunchConfiguration('gps_baud')
    laser_frame = LaunchConfiguration('laser_frame')
    camera_frame = LaunchConfiguration('camera_frame')
    global_ekf = LaunchConfiguration('global_ekf')

    ld = LaunchDescription([
        DeclareLaunchArgument('gps', default_value='true'),
        DeclareLaunchArgument('gps_port', default_value='/dev/gps'),
        DeclareLaunchArgument('gps_baud', default_value='115200'),
        DeclareLaunchArgument('laser_frame', default_value='laser'),
        DeclareLaunchArgument('camera_frame', default_value='oak'),
        DeclareLaunchArgument('global_ekf', default_value='true'),
    ])

    # --- where each sensor sits on the car ---
    ld.add_action(static_tf('gps', 'gps', *SENSOR_MOUNTS['gps']))
    ld.add_action(static_tf('laser', laser_frame, *SENSOR_MOUNTS['laser']))
    ld.add_action(static_tf('camera', camera_frame, *SENSOR_MOUNTS['camera']))

    # --- GPS driver: /fix (position) and /vel (course + speed) ---
    ld.add_action(Node(
        condition=IfCondition(PythonExpression(["'", gps, "' == 'true' and '", global_ekf, "' == 'true'"])),
        package='nmea_navsat_driver', executable='nmea_serial_driver',
        name='nmea_navsat_driver', output='screen',
        parameters=[{
            'port': gps_port,
            'baud': ParameterValue(gps_baud, value_type=int),
            'frame_id': 'gps',
        }],
    ))

    # --- odometry covariance + GPS course -> heading ---
    ld.add_action(ExecuteProcess(
        cmd=['python3', HELPER, '--ros-args',
             '-r', '__node:=fusion_helpers', '--params-file', CONFIG],
        output='screen', name='fusion_helpers',
    ))

    # --- local EKF: smooth motion, odom -> base_link ---
    ld.add_action(Node(
        package='robot_localization', executable='ekf_node',
        name='ekf_local', output='screen', parameters=[CONFIG],
        remappings=[('odometry/filtered', '/odometry/local')],
    ))

    # --- global EKF: GPS-anchored position, map -> odom ---
    ld.add_action(Node(
        condition=IfCondition(global_ekf),
        package='robot_localization', executable='ekf_node',
        name='ekf_global', output='screen', parameters=[CONFIG],
        remappings=[('odometry/filtered', '/odometry/global')],
    ))

    # --- GPS lat/lon -> map x/y ---
    ld.add_action(Node(
        condition=IfCondition(global_ekf),
        package='robot_localization', executable='navsat_transform_node',
        name='navsat_transform', output='screen', parameters=[CONFIG],
        remappings=[
            ('gps/fix', '/fix'),
            ('odometry/filtered', '/odometry/global'),
            ('imu/data', '/gps/heading'),
            ('odometry/gps', '/odometry/gps'),
            ('gps/filtered', '/gps/filtered'),
        ],
    ))

    return ld
