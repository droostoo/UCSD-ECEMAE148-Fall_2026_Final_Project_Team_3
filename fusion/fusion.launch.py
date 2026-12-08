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
    camera_tf:=false      don't publish the camera's position (use this when the OAK-D
                          driver is running: it publishes base_link -> oak itself)
    wake_odom:=false      don't send the steering-centre command that wakes /odom
    wheel_model:=false    don't correct the wheels' turn and distance errors (on by default;
                          values in config/fusion.yaml)
    imu:=true             read the LSM6DSO (imu_reader.py -> /imu/data) and take the turn
                          rate from its gyroscope instead of the steering. Off by default
"""
import math
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import PythonExpression
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

HERE = os.path.dirname(os.path.realpath(__file__))
CONFIG = os.path.join(HERE, 'config', 'fusion.yaml')
HELPER = os.path.join(HERE, 'fusion_helpers.py')
IMU_READER = os.path.join(HERE, 'imu_reader.py')
IMU_TOPIC = '/imu/data'
IMU_ATTITUDE = os.path.join(HERE, 'imu_attitude.py')
IMU_PLATE = os.path.join(HERE, 'config', 'imu_plate.yaml')    # written by imu_plate.py --save; absent = plate counts as level

# ---------------------------------------------------------------------------
# Sensor positions relative to base_link, in metres and radians.
# base_link = centre of the REAR AXLE, at ground level.
#   x = forward, y = left, z = up
#   yaw   = rotation to the left
#   pitch = tilt DOWNWARD (nose down is positive)
#   roll  = lean to the RIGHT (right side lower is positive)
# Positions measured on the car on 2026-12-01. The camera's height, pitch and
# roll come from floor_calib.py (plane fit to the floor, car on its wheels).
# ---------------------------------------------------------------------------
SENSOR_MOUNTS = {
    # name   : (x,     y,     z,     yaw, pitch, roll)
    'gps':     (0.186, 0.050, 0.135, 0.0, 0.0,   0.0),     # antenna centre, 5 cm left of centre
    'laser':   (0.395, 0.000, 0.145, 0.0, 0.0,   0.0),     # LiDAR centre, 0 deg = forward (box test)
    'camera':  (0.320, 0.000, 0.263, 0.0, 0.176, -0.042),  # OAK-D Lite: 10.1 deg down, right side 2.4 deg higher
    # LSM6DSO, measured 2026-12-02 to the centre of the chip. Chip side up, turned half a
    # turn: its x axis points BACKWARD (imu_check.py: lifting the front read negative x,
    # a left turn read positive z, flat read +1.03 g on z).
    'imu':     (0.080, 0.044, 0.136, math.pi, 0.0, 0.0),
}


def imu_filter_params(slot):
    """What a filter needs to use the gyroscope: its turn rate (vyaw) and nothing else.

    slot = which imuN name is free in that filter (ekf_global already uses imu0 for the
    GPS heading). The wheels keep giving the speed. Their turn rate is still listed in
    odom0_config, but fusion_helpers marks it as very uncertain while the IMU is in use
    (odom_yawrate_std_with_imu), so it only matters if the IMU stops.
    """
    name = f'imu{slot}'
    return {
        name: IMU_TOPIC,
        f'{name}_config': [False, False, False,
                           False, False, False,
                           False, False, False,
                           False, False, True,
                           False, False, False],
        f'{name}_differential': False,
        f'{name}_relative': False,
        f'{name}_queue_size': 50,
        f'{name}_remove_gravitational_acceleration': False,   # acceleration is not used
    }


EKF_LOCAL_IMU = imu_filter_params(0)
EKF_GLOBAL_IMU = imu_filter_params(1)


def static_tf(name, child_frame, x, y, z, yaw, pitch, roll=0.0, condition=None):
    return Node(
        condition=condition,
        package='tf2_ros', executable='static_transform_publisher',
        name=f'tf_base_link_to_{name}',
        arguments=['--x', str(x), '--y', str(y), '--z', str(z),
                   '--yaw', str(yaw), '--pitch', str(pitch), '--roll', str(roll),
                   '--frame-id', 'base_link', '--child-frame-id', child_frame],
    )


def generate_launch_description():
    gps = LaunchConfiguration('gps')
    gps_port = LaunchConfiguration('gps_port')
    gps_baud = LaunchConfiguration('gps_baud')
    laser_frame = LaunchConfiguration('laser_frame')
    camera_frame = LaunchConfiguration('camera_frame')
    global_ekf = LaunchConfiguration('global_ekf')
    camera_tf = LaunchConfiguration('camera_tf')
    wake_odom = LaunchConfiguration('wake_odom')
    wheel_model = LaunchConfiguration('wheel_model')
    imu = LaunchConfiguration('imu')
    attitude = LaunchConfiguration('attitude')

    def global_and_imu(want_imu):
        return IfCondition(PythonExpression(
            ["'", global_ekf, "' == 'true' and ('", imu, "' == 'true') == ", str(want_imu)]))

    ld = LaunchDescription([
        DeclareLaunchArgument('gps', default_value='true'),
        DeclareLaunchArgument('gps_port', default_value='/dev/gps'),
        DeclareLaunchArgument('gps_baud', default_value='115200'),
        DeclareLaunchArgument('laser_frame', default_value='laser'),
        DeclareLaunchArgument('camera_frame', default_value='oak'),
        DeclareLaunchArgument('global_ekf', default_value='true'),
        DeclareLaunchArgument('camera_tf', default_value='true'),
        DeclareLaunchArgument('wake_odom', default_value='true'),
        DeclareLaunchArgument('wheel_model', default_value='true'),
        DeclareLaunchArgument('imu', default_value='false'),
        DeclareLaunchArgument('attitude', default_value='true'),
    ])

    # --- where each sensor sits on the car ---
    ld.add_action(static_tf('gps', 'gps', *SENSOR_MOUNTS['gps']))
    ld.add_action(static_tf('laser', laser_frame, *SENSOR_MOUNTS['laser']))
    ld.add_action(static_tf('camera', camera_frame, *SENSOR_MOUNTS['camera'],
                            condition=IfCondition(camera_tf)))
    ld.add_action(static_tf('imu', 'imu_link', *SENSOR_MOUNTS['imu']))

    # --- IMU: gyroscope + accelerometer -> /imu/data ---
    ld.add_action(ExecuteProcess(
        condition=IfCondition(imu),
        cmd=['python3', IMU_READER, '--ros-args',
             '-r', '__node:=imu_reader', '--params-file', CONFIG],
        output='screen', name='imu_reader',
    ))

    # --- the car's pitch and roll from the IMU (/car/pitch_deg, /car/roll_deg). Publishes only. ---
    # The plate's own tilt is NOT in SENSOR_MOUNTS (the filters use only the turn rate, which a
    # degree or two of tilt does not change): it is in config/imu_plate.yaml, measured by imu_plate.py.
    imu_x, imu_y, _, imu_yaw, _, _ = SENSOR_MOUNTS['imu']
    attitude_cmd = ['python3', IMU_ATTITUDE, '--ros-args', '-r', '__node:=imu_attitude', '--params-file', CONFIG]
    if os.path.exists(IMU_PLATE):
        attitude_cmd += ['--params-file', IMU_PLATE]
    attitude_cmd += ['-p', 'mount_yaw:=%r' % float(imu_yaw), '-p', 'lever_x:=%r' % float(imu_x),
                     '-p', 'lever_y:=%r' % float(imu_y)]
    ld.add_action(ExecuteProcess(
        condition=IfCondition(PythonExpression(["'", imu, "' == 'true' and '", attitude, "' == 'true'"])),
        cmd=attitude_cmd, output='screen', name='imu_attitude',
    ))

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
             '-r', '__node:=fusion_helpers', '--params-file', CONFIG,
             '-p', ['auto_centre_steering:=', wake_odom],
             '-p', ['use_wheel_model:=', wheel_model],
             '-p', ['use_imu:=', imu]],
        output='screen', name='fusion_helpers',
    ))

    # --- local EKF: smooth motion, odom -> base_link ---
    # Two entries, one of which runs: without the IMU exactly as before, with it the
    # same settings plus the gyroscope's turn rate.
    ld.add_action(Node(
        condition=UnlessCondition(imu),
        package='robot_localization', executable='ekf_node',
        name='ekf_local', output='screen', parameters=[CONFIG],
        remappings=[('odometry/filtered', '/odometry/local')],
    ))
    ld.add_action(Node(
        condition=IfCondition(imu),
        package='robot_localization', executable='ekf_node',
        name='ekf_local', output='screen', parameters=[CONFIG, EKF_LOCAL_IMU],
        remappings=[('odometry/filtered', '/odometry/local')],
    ))

    # --- global EKF: GPS-anchored position, map -> odom ---
    ld.add_action(Node(
        condition=global_and_imu(False),
        package='robot_localization', executable='ekf_node',
        name='ekf_global', output='screen', parameters=[CONFIG],
        remappings=[('odometry/filtered', '/odometry/global')],
    ))
    ld.add_action(Node(
        condition=global_and_imu(True),
        package='robot_localization', executable='ekf_node',
        name='ekf_global', output='screen', parameters=[CONFIG, EKF_GLOBAL_IMU],
        remappings=[('odometry/filtered', '/odometry/global')],
    ))

    # --- GPS lat/lon -> map x/y ---
    ld.add_action(Node(
        condition=IfCondition(global_ekf),
        package='robot_localization', executable='navsat_transform_node',
        name='navsat_transform', output='screen', parameters=[CONFIG],
        remappings=[
            ('gps/fix', '/gps/fix_cov'),   # /fix with a realistic accuracy, from fusion_helpers
            ('odometry/filtered', '/odometry/global'),
            ('imu/data', '/gps/heading'),
            ('odometry/gps', '/odometry/gps'),
            ('gps/filtered', '/gps/filtered'),
        ],
    ))

    return ld
