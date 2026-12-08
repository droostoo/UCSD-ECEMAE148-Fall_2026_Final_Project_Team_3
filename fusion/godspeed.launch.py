"""
godspeed.launch.py - start the whole car in one terminal. (Called bringup.launch.py up to v35.)

    ros2 launch /home/projects/final_project/fusion/godspeed.launch.py

Starts, by default:
    motor controller + wheel odometry   (ucsd_robocar_actuator2_pkg vesc_odom.launch.py)
    IMU and filter 1                    (imu_reader.py, fusion.launch.py: wheels + gyro)
    LiDAR                               (ucsd_robocar_sensor2_pkg lidar_ld06.launch.py)
    LiDAR self-filter                   (scan_filter.py -> /scan_filtered)
    camera                              (OAK-D Lite: colour, depth, light point cloud)
    startup countdown                   (startup_guard.py: HANDS OFF until READY)
    Foxglove bridge                     (ws://<car>:8765, view-only)

AFTER LAUNCHING, DON'T TOUCH OR DRIVE THE CAR until the terminal (and Foxglove) says READY.
The gyro is zeroed while the car is still; the TX15 does nothing until then.

Switches (name:=true or name:=false):
    motors      true   motor controller and wheel odometry. With motors:=false the
                       car is treated as standing still: odom -> base_link is fixed,
                       so the same Foxglove layout (display frame odom) still works
    lidar       true   LiDAR driver and the self-filter
    foxglove    true   Foxglove bridge on port 8765
    foxglove_readonly  true   viewers can watch but not drive or change settings
    gps         auto   GPS driver. auto = started with localizer2 if the receiver is plugged
                       in, so GPS joins filter 2 by itself. true = always (needed with
                       global_ekf:=true). false = never (another launch runs it)
    global_ekf  false  the older east/north GPS filter, without a map (needs gps:=true;
                       cannot run together with localizer2)
    wheel_model true   correct the wheels: left turns x1.018, right turns x1.070, distance
                       x1.046 (measured against SLAM indoors and GPS outdoors; values in
                       config/fusion.yaml). wheel_model:=false gives the raw wheels
    imu         true   LSM6DSO gyroscope: the filters take the turn rate from it instead of
                       from the steering (imu_reader.py -> /imu/data). If it stops sending,
                       the steering takes over by itself
    attitude    true   with imu: the car's pitch and roll on /car/pitch_deg and /car/roll_deg, and its
                       own acceleration on /car/accel (imu_attitude.py). Publishes only: it feeds
                       no filter. Uses config/imu_plate.yaml if imu_plate.py --save has made it
    localizer2  false  localizer 2 (filter 2): build a LiDAR map with slam_toolbox and keep
                       the car's position on it (SLAM + wheels + gyro, + GPS when usable).
                       The old name mapping:=true still works
    lidar_input slam   with localizer2: the map filter's LiDAR input. slam = slam_toolbox's pose (as
                       before). fit = 12 m LiDAR snapshots fitted onto the map so far (lidar_fit.py, v49).
                       both = each where it is strong: slam_toolbox while the LiDAR sees plenty and it moves
                       as wheels + gyro say, the fitted snapshots whenever one fits clearly.
                       (fit and both are not yet driven: replay a recording with them first)
    map_filter  true   with localizer2: run filter 2. false = slam_toolbox alone sets the
                       position on the map, as up to v33
    camera      true   OAK-D Lite: colour, depth and a light 3D point cloud
                       (stop the class camera launch first; only one program
                       can use the camera)
    terrain     false  with camera: run the camera with the team's terrain network (PP-LiteSeg, from
                       terrain_ai) instead of the ROS camera driver (oak_terrain.py). Depth comes
                       out on the same topics as before; added are /terrain/labels (a class per
                       pixel) and /terrain/overlay/compressed (the picture to watch in Foxglove).
                       Needs /home/projects/terrain_ai/.venv; settings: oak_terrain in fusion.yaml
    terrain_map true   with camera and terrain: paint the terrain classes onto the map
                       (terrain_map.py -> /terrain/map_points to look at, /terrain/grid as a cost
                       layer). Publishes only
    camera_grid false  with camera: turn the depth into a map layer of obstacles
                       (obstacle_grid.py -> /camera/obstacle_grid). Needs localizer2:=true
                       for a grid that stays put
    teleop      false  drive with the TX15 through ROS (rc_teleop.py -> /teleop).
                       Don't run Donkey Car at the same time
    floor_filter  false  remove LiDAR readings that could be the tilted beam hitting
                       the floor ahead of the car (settings in config/fusion.yaml)
    countdown   true   the startup countdown (startup_guard.py) and the TX15 hold that
                       goes with it. Settings: startup_guard in config/fusion.yaml

Examples:
    ... godspeed.launch.py                                          view the sensors in Foxglove
    ... godspeed.launch.py teleop:=true localizer2:=true floor_filter:=true
                                                                    drive with the TX15, map, GPS by itself
    ... godspeed.launch.py teleop:=true localizer2:=true camera:=false
                                                                    the same without the camera (lighter)
    ... godspeed.launch.py teleop:=true gps:=true global_ekf:=true  outdoors, east/north filter, no map

Ctrl-C stops everything.

Each included launch file runs inside its own GroupAction. Launch arguments are
otherwise shared between every included file: the motor launch and the LiDAR
launch both have an argument called "topic_name", and without the groups the
motor launch's value (ackermann_cmd) leaked into the LiDAR launch, which then
published its scans on /ackermann_cmd instead of /scan.
"""
import importlib.util
import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, GroupAction,
                            IncludeLaunchDescription)
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.realpath(__file__))
CONFIG = os.path.join(HERE, 'config', 'fusion.yaml')
SCAN_FILTER = os.path.join(HERE, 'scan_filter.py')
DEPTH_CLOUD = os.path.join(HERE, 'depth_cloud.py')
OAK_TERRAIN = os.path.join(HERE, 'oak_terrain.py')
TERRAIN_MAP = os.path.join(HERE, 'terrain_map.py')
RC_TELEOP = os.path.join(HERE, 'rc_teleop.py')
STARTUP_GUARD = os.path.join(HERE, 'startup_guard.py')
OBSTACLE_GRID = os.path.join(HERE, 'obstacle_grid.py')
OAK_CONFIG = os.path.join(HERE, 'config', 'oak.yaml')
FOXGLOVE_PORT = 8765


def camera_mount():
    """The camera's measured position, read from fusion.launch.py so it lives in one place."""
    spec = importlib.util.spec_from_file_location(
        'team3_fusion_launch', os.path.join(HERE, 'fusion.launch.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    x, y, z, yaw, pitch, roll = mod.SENSOR_MOUNTS['camera']
    return {'cam_pos_x': str(x), 'cam_pos_y': str(y), 'cam_pos_z': str(z),
            'cam_yaw': str(yaw), 'cam_pitch': str(pitch), 'cam_roll': str(roll)}


def share(pkg, *path):
    return os.path.join(get_package_share_directory(pkg), *path)


def isolated(launch_file, arguments, condition=None):
    """Include a launch file so that its launch arguments cannot leak into,
    or be overridden by, any other included launch file."""
    return GroupAction(
        [IncludeLaunchDescription(PythonLaunchDescriptionSource(launch_file),
                                  launch_arguments=arguments.items())],
        scoped=True, forwarding=True, condition=condition)


def generate_launch_description():
    motors = LaunchConfiguration('motors')
    lidar = LaunchConfiguration('lidar')
    foxglove = LaunchConfiguration('foxglove')
    readonly = LaunchConfiguration('foxglove_readonly')
    gps = LaunchConfiguration('gps')
    global_ekf = LaunchConfiguration('global_ekf')
    wheel_model = LaunchConfiguration('wheel_model')
    imu = LaunchConfiguration('imu')
    attitude = LaunchConfiguration('attitude')
    # localizer2 is on if either name is used (mapping was its name up to v35)
    localizer2 = PythonExpression(["'true' if '", LaunchConfiguration('localizer2'), "' == 'true' or '",
                                   LaunchConfiguration('mapping'), "' == 'true' else 'false'"])
    map_filter = LaunchConfiguration('map_filter')
    camera = LaunchConfiguration('camera')
    camera_grid = LaunchConfiguration('camera_grid')
    terrain = LaunchConfiguration('terrain')
    terrain_map = LaunchConfiguration('terrain_map')
    teleop = LaunchConfiguration('teleop')
    floor_filter = LaunchConfiguration('floor_filter')
    countdown = LaunchConfiguration('countdown')
    # the ROS camera driver publishes base_link -> oak itself, so fusion must not. With
    # terrain:=true the driver is not started (oak_terrain.py runs the camera), so fusion does.
    fusion_camera_tf = PythonExpression(["'false' if '", camera, "' == 'true' and '", terrain,
                                         "' != 'true' else 'true'"])

    def both(a, b):
        return IfCondition(PythonExpression(["'", a, "' == 'true' and '", b, "' == 'true'"]))

    def first_not_second(a, b):
        return IfCondition(PythonExpression(["'", a, "' == 'true' and '", b, "' != 'true'"]))

    return LaunchDescription([
        DeclareLaunchArgument('motors', default_value='true'),
        DeclareLaunchArgument('lidar', default_value='true'),
        DeclareLaunchArgument('foxglove', default_value='true'),
        DeclareLaunchArgument('foxglove_readonly', default_value='true'),
        DeclareLaunchArgument('gps', default_value='auto'),
        DeclareLaunchArgument('global_ekf', default_value='false'),
        DeclareLaunchArgument('wheel_model', default_value='true'),
        DeclareLaunchArgument('imu', default_value='true'),
        DeclareLaunchArgument('attitude', default_value='true'),
        DeclareLaunchArgument('localizer2', default_value='false'),
        DeclareLaunchArgument('mapping', default_value='false'),     # old name for localizer2
        DeclareLaunchArgument('map_filter', default_value='true'),
        DeclareLaunchArgument('lidar_input', default_value='slam'),   # v49: slam | fit | both (localizer2's LiDAR input)
        DeclareLaunchArgument('saved_map', default_value=''),         # v51: a saved map to fit onto (godspeed_drive.launch.py)
        DeclareLaunchArgument('camera', default_value='true'),
        DeclareLaunchArgument('camera_grid', default_value='false'),
        DeclareLaunchArgument('terrain', default_value='false'),
        DeclareLaunchArgument('terrain_map', default_value='true'),
        DeclareLaunchArgument('teleop', default_value='false'),
        DeclareLaunchArgument('floor_filter', default_value='false'),
        DeclareLaunchArgument('countdown', default_value='true'),
        DeclareLaunchArgument('rc_yield', default_value='false'),     # v69: rc_teleop lets /drive through (godspeed_drive drive:=true)

        # --- startup countdown: HANDS OFF until everything started here is up ---
        ExecuteProcess(
            cmd=['python3', STARTUP_GUARD, '--ros-args',
                 '-r', '__node:=startup_guard', '--params-file', CONFIG,
                 '-p', ['wait_motors:=', motors],
                 '-p', ['wait_lidar:=', lidar],
                 '-p', ['wait_imu:=', imu],
                 '-p', ['wait_localizer2:=', PythonExpression(
                     ["'true' if '", lidar, "' == 'true' and '", localizer2, "' == 'true' else 'false'"])],
                 '-p', ['wait_camera:=', camera],
                 # v65: on a saved map slam_toolbox is off, so localizer 2 is up when the map filter publishes
                 '-p', ['localizer2_topic:=', PythonExpression(
                     ["'/odometry/map' if '", LaunchConfiguration('saved_map'), "' != '' and '",
                      LaunchConfiguration('lidar_input'), "' == 'fit' else '/map'"])]],
            output='screen', name='startup_guard',
            condition=IfCondition(countdown)),

        # --- motor controller + wheel odometry (/odom) ---
        isolated(
            share('ucsd_robocar_actuator2_pkg', 'launch', 'vesc_odom.launch.py'),
            {'topic_name': 'ackermann_cmd'},
            IfCondition(motors)),

        # --- TX15 driving through ROS (/dev/input/js0 -> /teleop) ---
        ExecuteProcess(
            cmd=['python3', RC_TELEOP, '--ros-args',
                 '-r', '__node:=rc_teleop', '--params-file', CONFIG,
                 '-p', ['hold_until_ready:=', countdown],
                 '-p', ['yield_to_autonomy:=', LaunchConfiguration('rc_yield')]],
            output='screen', name='rc_teleop',
            condition=IfCondition(teleop)),

        # --- sensor fusion (/odometry/local, sensor positions on the car) ---
        isolated(
            os.path.join(HERE, 'fusion.launch.py'),
            {'gps': gps, 'global_ekf': global_ekf, 'camera_tf': fusion_camera_tf,
             'wake_odom': motors, 'wheel_model': wheel_model, 'imu': imu, 'attitude': attitude}),

        # --- motors off: the car is standing still, so odom -> base_link is fixed ---
        Node(
            package='tf2_ros', executable='static_transform_publisher',
            name='tf_odom_to_base_link_parked',
            arguments=['--frame-id', 'odom', '--child-frame-id', 'base_link'],
            condition=UnlessCondition(motors)),

        # --- LiDAR (/scan) and the self-filter (/scan_filtered) ---
        isolated(
            share('ucsd_robocar_sensor2_pkg', 'launch', 'lidar_ld06.launch.py'),
            {'topic_name': 'scan'},
            IfCondition(lidar)),
        ExecuteProcess(
            cmd=['python3', SCAN_FILTER, '--ros-args',
                 '-r', '__node:=scan_filter', '--params-file', CONFIG,
                 '-p', ['floor_filter:=', floor_filter]],
            output='screen', name='scan_filter',
            condition=IfCondition(lidar)),

        # --- localizer 2: LiDAR map (slam_toolbox) + filter 2 (+ GPS by itself) ---
        isolated(
            os.path.join(HERE, 'localizer2.launch.py'),
            {'map_filter': map_filter, 'imu': imu, 'gps': gps, 'global_ekf': global_ekf,
             'lidar_input': LaunchConfiguration('lidar_input'), 'saved_map': LaunchConfiguration('saved_map')},
            both(lidar, localizer2)),

        # --- OAK-D Lite: colour + depth (/oak/...), and a light point cloud ---
        isolated(
            share('depthai_ros_driver', 'launch', 'camera.launch.py'),
            dict({'name': 'oak', 'parent_frame': 'base_link',
                  'camera_model': 'OAK-D-LITE', 'params_file': OAK_CONFIG,
                  'pointcloud.enable': 'false', 'rectify_rgb': 'false',
                  'use_rviz': 'false'}, **camera_mount()),
            first_not_second(camera, terrain)),
        # ... or, with terrain:=true, the camera run by the terrain environment (depth on the same
        # topics, plus the terrain labels). The picture frame sits on 'oak' the usual way for a
        # camera: z forward, x right, y down.
        ExecuteProcess(
            cmd=['python3', OAK_TERRAIN, '--ros-args',
                 '-r', '__node:=oak_terrain', '--params-file', CONFIG],
            output='screen', name='oak_terrain',
            condition=both(camera, terrain)),
        ExecuteProcess(
            cmd=['python3', TERRAIN_MAP, '--ros-args',
                 '-r', '__node:=terrain_map', '--params-file', CONFIG],
            output='screen', name='terrain_map',
            condition=IfCondition(PythonExpression(["'", camera, "' == 'true' and '", terrain, "' == 'true' and '",
                                                    terrain_map, "' == 'true'"]))),
        Node(
            package='tf2_ros', executable='static_transform_publisher',
            name='tf_oak_to_picture',
            arguments=['--frame-id', 'oak', '--child-frame-id', 'oak_rgb_camera_optical_frame',
                       '--roll', str(-math.pi / 2), '--pitch', '0', '--yaw', str(-math.pi / 2)],
            condition=both(camera, terrain)),
        ExecuteProcess(
            cmd=['python3', DEPTH_CLOUD, '--ros-args',
                 '-r', '__node:=depth_cloud', '--params-file', CONFIG],
            output='screen', name='depth_cloud',
            condition=IfCondition(camera)),
        ExecuteProcess(
            cmd=['python3', OBSTACLE_GRID, '--ros-args',
                 '-r', '__node:=obstacle_grid', '--params-file', CONFIG],
            output='screen', name='obstacle_grid',
            condition=both(camera, camera_grid)),

        # --- Foxglove bridge ---
        # View-only: watching topics and the node graph works; publishing,
        # calling services and changing parameters from Foxglove does not.
        Node(
            package='foxglove_bridge', executable='foxglove_bridge',
            name='foxglove_bridge', output='screen',
            parameters=[{'port': FOXGLOVE_PORT,
                         'capabilities': ['connectionGraph', 'assets']}],
            condition=both(foxglove, readonly)),
        Node(
            package='foxglove_bridge', executable='foxglove_bridge',
            name='foxglove_bridge', output='screen',
            parameters=[{'port': FOXGLOVE_PORT}],
            condition=first_not_second(foxglove, readonly)),
    ])
