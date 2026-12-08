"""
replay.launch.py - run a recorded drive again through one setup, with no car.

    ros2 launch /home/projects/final_project/fusion/replay.launch.py setup:=slam name:=slam_basic

STOP godspeed.launch.py FIRST. Both publish the same topics and frames.

The recording's raw sensor data (/scan, /odom, /tf_static) is played back with its
original timestamps. The live results in the recording (/tf, /map, /pose,
/odometry/local, /scan_filtered) are NOT played, so each setup works everything
out again from the same inputs.

Arguments:
    bag             /home/projects/bags/apartment_dec02   the recording folder
    setup           slam        wheels | slam | slam_ekf | gps
                                  wheels    wheel odometry only (ekf_local)
                                  slam      + slam_toolbox, as on the car
                                  slam_ekf  + the map filter, as the car runs it with
                                            localizer2:=true since v34 (config/map_filter.yaml):
                                            SLAM + wheels (+ gyro with imu:=true, + GPS by
                                            itself if the recording holds /fix)
                                  gps       outdoor recordings: wheels + GPS position +
                                            GPS heading, as godspeed gps:=true global_ekf:=true
                                            runs it. Plays /fix, /vel and /odom, and records
                                            the results to <name>/bag for gps_report.py
    wheel_model     false       true = correct the wheels with the measured values in
                                config/fusion.yaml, as the car now does by default.
                                Replays default to false so the raw wheels stay the baseline
    imu             false       true = take the turn rate from the recorded gyroscope
                                (/imu/data), as godspeed imu:=true does. The recording must
                                have been made with imu:=true
    slam_profile    default     default | tuned | tight | loose | gyro
                                  How strongly slam_toolbox's scan matching is held to the
                                  heading it is given (from the wheels, or the gyroscope with
                                  imu:=true). tight and loose move the two settings that
                                  control it in opposite directions, so a comparison shows
                                  which way helps. tuned = the profile used on 2 Dec
    floor_filter    true        LiDAR floor filter on or off
    yaw_rate_scale  1.0         multiply the wheels' turn rate (experiment; 1.0 = as on the car)
    yaw_trim_per_m  0.0         wheel model: turn added per metre driven, rad/m (fit_wheels.py)
    speed_scale     1.0         wheel model: multiply the wheels' speed (fit_wheels.py)
    loop_search     (empty)     slam_toolbox's loop_search_maximum_distance in metres for this
                                replay only (config/slam.yaml has 3.0: how far from where it
                                thinks it is SLAM looks for a place it has been before. On a
                                loop of 100 m or more the drift can be larger than that, and
                                the two ends of the loop are then never joined)
    loop_window     (empty)     slam_toolbox's loop_search_space_dimension in metres for this
                                replay only (config/slam.yaml has 8.0 = 4 m to each side: how far
                                it slides the new scan over the old ones when it tries to join a
                                loop. A drift larger than half this cannot be joined, however
                                far loop_search looks)
    lidar_input     slam        setup:=slam_ekf: the map filter's LiDAR input. slam = slam_toolbox's pose,
                                fit = lidar_fit.py (12 m snapshots fitted onto the map so far, v49),
                                both = both, slam_toolbox's held back while it disagrees with wheels + gyro
    gps             auto        auto = GPS joins the map filter if the recording holds /fix;
                                false = leave GPS out, so every layer is placed by SLAM + wheels
                                + gyro only and lines up with the LiDAR map
    layers          false       true = also rebuild the camera layers from the recording: plays
                                /terrain/labels and the depth pictures (those the recording
                                holds) through terrain_map.py and obstacle_grid.py
    save_as         (empty)     a name: when the recording ends, save the map with all its layers
                                to /home/projects/maps/<save_as>/ (as map_save.py does)
    name            run         results go to /home/projects/replays/<name>/
    rate            1.0         playback speed. Faster is an experiment: slam_toolbox takes the
                                newest scan when it is free, so it uses fewer scans if the Pi
                                cannot keep up (map_build.py --rate)
    foxglove        true        view-only Foxglove bridge on port 8765

Results: /home/projects/replays/<name>/trajectory.csv, map.png, settings.txt.
The launch stops by itself a few seconds after the recording ends.
"""
import importlib.util
import os
import shutil

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess,
                            IncludeLaunchDescription, OpaqueFunction, Shutdown)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.realpath(__file__))
CONFIG = os.path.join(HERE, 'config', 'fusion.yaml')
REPLAY_CONFIG = os.path.join(HERE, 'config', 'map_filter.yaml')
SLAM_CONFIG = os.path.join(HERE, 'config', 'slam.yaml')
OUT_ROOT = '/home/projects/replays'
PLAY_TOPICS = ['/scan', '/odom', '/tf_static']
# the camera layers (layers:=true): what each needs from the recording, and the program that rebuilds it
LAYER_TOPICS = {'terrain_map.py': ['/terrain/labels', '/terrain/camera_info'],
                'obstacle_grid.py': ['/oak/stereo/image_raw', '/oak/stereo/camera_info']}
MAPS_ROOT = '/home/projects/maps'
GPS_PLAY_TOPICS = ['/fix', '/vel', '/odom', '/tf_static']
GPS_RECORD_TOPICS = ['/fix', '/vel', '/gps/heading', '/gps/fix_cov', '/gps/filtered',
                     '/odometry/gps', '/odometry/global', '/odometry/local']

# slam_toolbox settings changed by each profile (everything else stays as config/slam.yaml)
# angle_variance_penalty / minimum_angle_penalty set how much a scan match is marked down for
# turning away from the heading it started from. As far as I can tell from the Karto code
# (score factor = 1 - 0.2 * angle_difference^2 / angle_variance_penalty, never below
# minimum_angle_penalty) SMALLER values hold the match CLOSER to the given heading. That
# is the opposite of what the 'tuned' comment said until v32, and it is not confirmed on
# the car, which is why 'tight' and 'loose' go both ways.
SLAM_PROFILES = {
    'default': {},                         # angle_variance_penalty 1.0, minimum_angle_penalty 0.9
    'tuned': {
        'minimum_travel_heading': 0.1,     # rad: a scan every ~6 deg of turn (was 0.2)
        'angle_variance_penalty': 0.5,
        'minimum_angle_penalty': 0.7,
    },
    'tight': {
        'angle_variance_penalty': 0.25,
        'minimum_angle_penalty': 0.5,
    },
    'loose': {
        'angle_variance_penalty': 4.0,
        'minimum_angle_penalty': 0.95,
    },
    # v46, from plaza2 (7 Dec): wheels + gyro alone drew both laps of the plaza parallel, while
    # SLAM's heading jumped 3 to 8 deg from one scan to the next (250 times in 770 s), wandered up
    # to 35 deg from the gyro, and ended 22 deg off: the outer walls came out twice, turned.
    # Scan matching is free to turn a scan 20 deg either way from the heading it is given, at
    # almost no cost. This profile lets it turn 3 deg at most, in 0.5 deg steps, and marks a
    # match down the further it turns. Needs imu:=true (the given heading must be the gyro's).
    'gyro': {
        'coarse_search_angle_offset': 0.0524,    # rad = 3 deg either way (was 0.349 = 20 deg)
        'coarse_angle_resolution': 0.00873,      # rad = 0.5 deg steps (was 2 deg)
        'fine_search_angle_offset': 0.00175,     # rad = 0.1 deg steps in the final pass (was 0.2)
        'angle_variance_penalty': 0.05,          # was 1.0; smaller holds closer (see above)
    },
}


def fusion_launch():
    """fusion.launch.py as a module: sensor positions and the IMU filter settings live there."""
    spec = importlib.util.spec_from_file_location(
        'team3_fusion_launch', os.path.join(HERE, 'fusion.launch.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sensor_mounts():
    return fusion_launch().SENSOR_MOUNTS


def bag_has_topic(bag, topic):
    try:
        with open(os.path.join(bag, 'metadata.yaml')) as f:
            info = yaml.safe_load(f)['rosbag2_bagfile_information']
        return any(t['topic_metadata']['name'] == topic for t in info['topics_with_message_count'])
    except Exception:
        return False


def static_tf(child, mount):
    x, y, z, yaw, pitch, roll = mount
    return Node(
        package='tf2_ros', executable='static_transform_publisher',
        name=f'tf_base_link_to_{child}',
        arguments=['--x', str(x), '--y', str(y), '--z', str(z),
                   '--yaw', str(yaw), '--pitch', str(pitch), '--roll', str(roll),
                   '--frame-id', 'base_link', '--child-frame-id', child],
        parameters=[{'use_sim_time': True}])


def slam_params_file(profile, publish_tf, name, loop_search='', loop_window=''):
    """config/slam.yaml with the profile's changes -> a temporary params file."""
    if profile not in SLAM_PROFILES:
        raise RuntimeError(f'slam_profile must be one of {sorted(SLAM_PROFILES)}, not "{profile}"')
    with open(SLAM_CONFIG) as f:
        cfg = yaml.safe_load(f)
    params = cfg['slam_toolbox']['ros__parameters']
    params.update(SLAM_PROFILES[profile])
    if loop_search:
        params['loop_search_maximum_distance'] = float(loop_search)
    if loop_window:
        params['loop_search_space_dimension'] = float(loop_window)
    if not publish_tf:
        params['transform_publish_period'] = 0.0   # 0 = slam_toolbox does not publish map -> odom
    path = f'/tmp/slam_replay_{name}.yaml'
    with open(path, 'w') as f:
        yaml.safe_dump(cfg, f)
    return path


def setup_actions(context):
    cfg = {k: LaunchConfiguration(k).perform(context) for k in
           ('bag', 'setup', 'slam_profile', 'floor_filter', 'yaw_rate_scale',
            'yaw_trim_per_m', 'speed_scale', 'wheel_model', 'imu', 'name', 'rate')}
    def opt(key, default):                             # arguments added in v42
        try:
            return LaunchConfiguration(key).perform(context)
        except Exception:
            return default
    cfg.update(loop_search=opt('loop_search', ''), gps=opt('gps', 'auto'), layers=opt('layers', 'false'),
               save_as=opt('save_as', ''), loop_window=opt('loop_window', ''), lidar_input=opt('lidar_input', 'slam'))
    if cfg['lidar_input'] not in ('slam', 'fit', 'both'):
        raise RuntimeError('lidar_input must be slam, fit or both, not "%s"' % cfg['lidar_input'])
    both = importlib.util.spec_from_file_location('team3_localizer2', os.path.join(HERE, 'localizer2.launch.py'))
    l2 = importlib.util.module_from_spec(both)
    both.loader.exec_module(l2)
    lidar_extra = {'pose0': '/lidar_fit/pose'} if cfg['lidar_input'] == 'fit' else (dict(l2.BOTH) if cfg['lidar_input'] == 'both' else {})
    if cfg['loop_search']:
        float(cfg['loop_search'])
    if cfg['loop_window'] and not 1.0 <= float(cfg['loop_window']) <= 40.0:
        raise RuntimeError('loop_window must be between 1 and 40 m')
    if cfg['save_as'] and not cfg['save_as'].replace('_', '').replace('-', '').isalnum():
        raise RuntimeError('save_as may hold letters, digits, - and _ only')
    setup = cfg['setup']
    if setup not in ('wheels', 'slam', 'slam_ekf', 'gps'):
        raise RuntimeError(f'setup must be wheels, slam, slam_ekf or gps, not "{setup}"')
    if cfg['wheel_model'] not in ('true', 'false'):
        raise RuntimeError(f'wheel_model must be true or false, not "{cfg["wheel_model"]}"')
    if cfg['imu'] not in ('true', 'false'):
        raise RuntimeError(f'imu must be true or false, not "{cfg["imu"]}"')
    if not os.path.isdir(cfg['bag']):
        raise RuntimeError(f'recording not found: {cfg["bag"]}')
    fusion = fusion_launch()
    use_imu = cfg['imu'] == 'true'
    if use_imu and not bag_has_topic(cfg['bag'], fusion.IMU_TOPIC):
        raise RuntimeError(f'imu:=true, but {cfg["bag"]} has no {fusion.IMU_TOPIC}. '
                           'Record with godspeed imu:=true and add /imu/data to the recording.')
    local_extra = dict(fusion.EKF_LOCAL_IMU) if use_imu else {}
    global_extra = dict(fusion.EKF_GLOBAL_IMU) if use_imu else {}
    imu_play = [fusion.IMU_TOPIC] if use_imu else []
    map_gps = setup == 'slam_ekf' and cfg['gps'] != 'false' and bag_has_topic(cfg['bag'], '/fix')
    if map_gps:
        imu_play += ['/fix', '/vel']
    float(cfg['yaw_rate_scale'])   # fail early on a typo
    float(cfg['yaw_trim_per_m'])
    float(cfg['speed_scale'])
    float(cfg['rate'])
    out_dir = os.path.join(OUT_ROOT, cfg['name'])
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'settings.txt'), 'w') as f:
        f.write(''.join(f'{k}: {v}\n' for k, v in cfg.items()))

    mounts = fusion.SENSOR_MOUNTS
    # the camera layers, rebuilt by the same programs that make them on the car
    layer_play, layer_actions = [], []
    if cfg['layers'] == 'true' and setup in ('slam', 'slam_ekf'):
        for program, topics in LAYER_TOPICS.items():
            if not all(bag_has_topic(cfg['bag'], t) for t in topics):
                continue
            layer_play += topics
            layer_actions.append(ExecuteProcess(
                cmd=['python3', os.path.join(HERE, program), '--ros-args',
                     '-r', '__node:=' + program[:-3], '--params-file', CONFIG, '-p', 'use_sim_time:=true'],
                output='screen', name=program[:-3]))
        if layer_actions:                                  # where the camera sits, whatever the recording holds
            layer_actions += [
                static_tf('oak', mounts['camera']),
                Node(package='tf2_ros', executable='static_transform_publisher', name='tf_oak_to_picture',
                     arguments=['--frame-id', 'oak', '--child-frame-id', 'oak_rgb_camera_optical_frame',
                                '--roll', '-1.5707963267948966', '--pitch', '0', '--yaw', '-1.5707963267948966'],
                     parameters=[{'use_sim_time': True}])]
    actions = [
        # sensor positions. The recording's /tf_static is played as well; these two
        # make sure the LiDAR's position is there whatever the recording holds.
        static_tf('gps', mounts['gps']),
        static_tf('laser', mounts['laser']),

        # wheel odometry -> /odom/with_cov. No steering wake-up: there is no car.
        ExecuteProcess(
            cmd=['python3', os.path.join(HERE, 'fusion_helpers.py'), '--ros-args',
                 '-r', '__node:=fusion_helpers', '--params-file', CONFIG,
                 '-p', 'use_sim_time:=true', '-p', 'auto_centre_steering:=false',
                 '-p', f'yaw_rate_scale:={float(cfg["yaw_rate_scale"])}',
                 '-p', f'yaw_trim_per_m:={float(cfg["yaw_trim_per_m"])}',
                 '-p', f'speed_scale:={float(cfg["speed_scale"])}',
                 '-p', f'use_wheel_model:={cfg["wheel_model"]}',
                 '-p', f'use_imu:={cfg["imu"]}'],
            output='screen', name='fusion_helpers'),

        # wheel filter: odom -> base_link (with imu:=true the turn rate comes from the gyroscope)
        Node(package='robot_localization', executable='ekf_node', name='ekf_local',
             output='screen', parameters=[CONFIG, dict(local_extra, use_sim_time=True)],
             remappings=[('odometry/filtered', '/odometry/local')]),


        # records where each setup thinks the car is; ends the launch when the recording ends
        ExecuteProcess(
            cmd=['python3', os.path.join(HERE, 'trajectory_logger.py'), '--out', out_dir]
                + (['--save-map', os.path.join(MAPS_ROOT, cfg['save_as'])] if cfg['save_as'] else []),
            output='screen', name='trajectory_logger', on_exit=Shutdown()),

        # the recording. --delay gives the programs above time to start.
        ExecuteProcess(
            cmd=['ros2', 'bag', 'play', cfg['bag'], '--clock', '100', '--delay', '8',
                 '--rate', cfg['rate'], '--topics']
                + (GPS_PLAY_TOPICS if setup == 'gps' else PLAY_TOPICS) + imu_play + layer_play,
            output='screen', name='bag_play'),
    ] + layer_actions
    if use_imu:
        # where the IMU sits (the recording's /tf_static has it too if it was made with v31 or later)
        actions.append(static_tf('imu_link', mounts['imu']))

    if setup != 'gps':
        # /scan -> /scan_filtered
        actions.append(ExecuteProcess(
            cmd=['python3', os.path.join(HERE, 'scan_filter.py'), '--ros-args',
                 '-r', '__node:=scan_filter', '--params-file', CONFIG,
                 '-p', 'use_sim_time:=true', '-p', f'floor_filter:={cfg["floor_filter"]}'],
            output='screen', name='scan_filter'))

    if setup == 'gps':
        out_bag = os.path.join(out_dir, 'bag')
        shutil.rmtree(out_bag, ignore_errors=True)      # ros2 bag record refuses an existing folder
        actions += [
            # GPS-anchored filter: wheels + GPS position + GPS heading -> map -> odom
            Node(package='robot_localization', executable='ekf_node', name='ekf_global',
                 output='screen', parameters=[CONFIG, dict(global_extra, use_sim_time=True)],
                 remappings=[('odometry/filtered', '/odometry/global')]),
            # GPS lat/lon -> map x/y (same remappings as fusion.launch.py)
            Node(package='robot_localization', executable='navsat_transform_node',
                 name='navsat_transform', output='screen',
                 parameters=[CONFIG, {'use_sim_time': True}],
                 remappings=[('gps/fix', '/gps/fix_cov'),
                             ('odometry/filtered', '/odometry/global'),
                             ('imu/data', '/gps/heading'),
                             ('odometry/gps', '/odometry/gps'),
                             ('gps/filtered', '/gps/filtered')]),
            # keep the results, so gps_report.py can read them like a recording
            ExecuteProcess(cmd=['ros2', 'bag', 'record', '-o', out_bag] + GPS_RECORD_TOPICS,
                           output='screen', name='bag_record'),
        ]

    if setup in ('slam', 'slam_ekf'):
        params = slam_params_file(cfg['slam_profile'], setup == 'slam', cfg['name'], cfg['loop_search'], cfg['loop_window'])
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('slam_toolbox'), 'launch', 'online_async_launch.py')),
            launch_arguments={'slam_params_file': params, 'use_sim_time': 'true'}.items()))

    if setup == 'slam_ekf':
        actions += [
            # slam_toolbox's /pose with a fixed, known uncertainty -> /slam/pose
            ExecuteProcess(
                cmd=['python3', os.path.join(HERE, 'slam_pose_relay.py'), '--ros-args',
                     '-r', '__node:=slam_pose_relay', '--params-file', REPLAY_CONFIG,
                     '-p', 'use_sim_time:=true'] + (['-p', 'motion_check:=true'] if cfg['lidar_input'] == 'both' else []),
                output='screen', name='slam_pose_relay'),
            # the map filter: SLAM position + wheel speeds -> map -> odom
            # (with imu:=true it also takes the turn rate from the gyroscope)
            Node(package='robot_localization', executable='ekf_node', name='ekf_map',
                 output='screen', parameters=[REPLAY_CONFIG, dict(global_extra, use_sim_time=True,
                                                                   **lidar_extra)],
                 remappings=[('odometry/filtered', '/odometry/map')]),
        ] + ([ExecuteProcess(
                cmd=['python3', os.path.join(HERE, 'lidar_fit.py'), '--ros-args',
                     '-r', '__node:=lidar_fit', '--params-file', REPLAY_CONFIG, '-p', 'use_sim_time:=true'],
                output='screen', name='lidar_fit')] if cfg['lidar_input'] in ('fit', 'both') else []) + [
            # GPS joins by itself when usable (nothing arrives if the recording has no /fix)
            ExecuteProcess(
                cmd=['python3', os.path.join(HERE, 'gps_to_map.py'), '--ros-args',
                     '-r', '__node:=gps_to_map', '--params-file', REPLAY_CONFIG,
                     '-p', 'use_sim_time:=true'],
                output='screen', name='gps_to_map'),
        ]
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('bag', default_value='/home/projects/bags/apartment_dec02'),
        DeclareLaunchArgument('setup', default_value='slam'),
        DeclareLaunchArgument('slam_profile', default_value='default'),
        DeclareLaunchArgument('floor_filter', default_value='true'),
        DeclareLaunchArgument('yaw_rate_scale', default_value='1.0'),
        DeclareLaunchArgument('yaw_trim_per_m', default_value='0.0'),
        DeclareLaunchArgument('speed_scale', default_value='1.0'),
        DeclareLaunchArgument('wheel_model', default_value='false'),
        DeclareLaunchArgument('imu', default_value='false'),
        DeclareLaunchArgument('name', default_value='run'),
        DeclareLaunchArgument('rate', default_value='1.0'),
        DeclareLaunchArgument('loop_search', default_value=''),
        DeclareLaunchArgument('loop_window', default_value=''),
        DeclareLaunchArgument('lidar_input', default_value='slam'),
        DeclareLaunchArgument('gps', default_value='auto'),
        DeclareLaunchArgument('layers', default_value='false'),
        DeclareLaunchArgument('save_as', default_value=''),
        DeclareLaunchArgument('foxglove', default_value='true'),
        OpaqueFunction(function=setup_actions),
        Node(package='foxglove_bridge', executable='foxglove_bridge', name='foxglove_bridge',
             output='screen',
             parameters=[{'port': 8765, 'capabilities': ['connectionGraph', 'assets'],
                          'use_sim_time': True}],
             condition=IfCondition(LaunchConfiguration('foxglove'))),
    ])
