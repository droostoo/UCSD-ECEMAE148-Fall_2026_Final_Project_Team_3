"""
godspeed_drive.launch.py - OPERATION MODE: the car set up to drive on a map, not to make one.          (new in v51)

    ros2 launch /home/projects/final_project/fusion/godspeed_drive.launch.py map:=plaza_v6
    ros2 launch /home/projects/final_project/fusion/godspeed_drive.launch.py                 (no saved map)

The opposite of godspeed_map.launch.py: nothing is recorded and no map pack is written; the Pi's time goes to
knowing where the car is and to what is in front of it NOW.
    localizer2    true
    lidar_input   with map:=<name>   fit: LiDAR snapshots are fitted onto the SAVED map's walls, so the car's
                                     position is a position on that map. It starts LOST wherever it is
                                     put down and finds itself (see WHERE THE CAR IS below).
                  without a map      both: slam_toolbox where the LiDAR sees plenty and it agrees with wheels +
                                     gyro, fitted snapshots otherwise.
    camera_grid   true    the live depth layers: /camera/obstacle_grid and /camera/profile_grid (steps, drops)
    terrain       true    the terrain network, /terrain/grid live
    teleop        true    the transmitter stays connected and overrides anything on /drive
    floor_filter  true
With map:=<name> the saved layers are also sent on /saved/map, /saved/terrain/grid,
/saved/camera/obstacle_grid, /saved/camera/profile_grid and /saved/cost (map_play.py --prefix /saved).
(/map itself is still slam_toolbox's map of this drive.)

WHERE THE CAR IS (v71, align:=slam, the default): localizer 2 runs exactly as when mapping (slam_toolbox +
    the map filter, its own frame `map`). map_align.py finds where that map lies on the saved one and holds
    it as TF saved -> map: drive 5 to 30 m by RC past walls, or click where the car is with "Publish 2D pose
    estimate". FOXGLOVE DISPLAY FRAME: saved. /map_align/status says FINDING or ON THE SAVED MAP; once on it,
    it is never "lost" again (checks only nudge the shift). The saved layers, the route and Nav2 are in
    `saved`; the live camera layers and slam_toolbox's /map stay in `map`.
    align:=fit: the v56-v70 way (lidar_fit.py instead of slam_toolbox; it could get lost).

THE NAVIGATOR (v56), started with map:=<name>:
    navigator_node.py plans on /saved/cost and shows the route on /navigator/path when a goal arrives
    (Foxglove 3D panel, "Publish pose"; display frame map). people.py finds people for it.
    drive              false  THE DEFAULT: commands go to /drive_preview and the car does not move.
                       true   commands go to /drive. The transmitter still overrides.
                              v69: the transmitter node then stays silent while its throttle is centred
                              (it used to send STOP always, which outranks /drive: the car never moved).
                              ANY throttle, or KILL, takes the car back AND drops the route.
    top_speed          1.0    m/s
    planner            nav2   THE DEFAULT (v67): the route comes from Nav2's Smac Hybrid-A* planner (planner_server,
                              started here in the namespace /godspeed, settings config/nav2_planner.yaml). Our own
                              planner is not run, except: when Nav2 gives no route (then ours is tried, and it
                              says so), and for a way round something that stands in the way.
                       ours   our planner (nav_core.py) only; Nav2 is not started.
    plan_on            cost   the saved map with every layer (grass slower, depth obstacles, steps, drops)
                       lidar  the LiDAR walls only: use it if specks in the depth layers block or bend the route
    navigator          true   false = no navigator and no people.py
    foxglove_readonly  true   false lets Foxglove send the goal - and lets ANYONE on the same network
                              publish to the car. Phone hotspot or home Wi-Fi only.

NOT RUN ON THE CAR YET.
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

HERE = os.path.dirname(os.path.realpath(__file__))
MAPS = '/home/projects/maps'
DRIVING = {'teleop': 'true', 'localizer2': 'true', 'terrain': 'true', 'terrain_map': 'true', 'camera': 'true',
           'camera_grid': 'true', 'floor_filter': 'true'}


def installed(package):
    try:
        from ament_index_python.packages import get_package_share_directory
        get_package_share_directory(package)
        return True
    except Exception:
        return False


def setup(context):
    name = LaunchConfiguration('map').perform(context)
    lidar_input = LaunchConfiguration('lidar_input').perform(context)
    extra = []
    if name:
        if not name.replace('_', '').replace('-', '').isalnum():
            raise RuntimeError('The map name may hold letters, digits, - and _ only.')
        if not os.path.exists(os.path.join(MAPS, name, 'layers.npz')):
            raise RuntimeError('No saved map called %s in %s (map_make.py makes one). Nothing was started.' % (name, MAPS))
    get = lambda k: LaunchConfiguration(k).perform(context)
    align = get('align')
    if align not in ('slam', 'fit'):
        raise RuntimeError('align must be slam (localizer 2 as when mapping + map_align.py) or fit (v56-v70).')
    frame = 'saved' if name and align == 'slam' else 'map'
    if name:
        lidar_input = lidar_input or ('slam' if align == 'slam' else 'fit')
        if align == 'fit' and lidar_input != 'fit':
            raise RuntimeError('With align:=fit the LiDAR input must be fit (slam_toolbox knows nothing of the saved map).')
        extra = [ExecuteProcess(cmd=['python3', os.path.join(HERE, 'map_play.py'), name, '--prefix', '/saved', '--frame', frame],
                                output='screen', name='saved_map')]
        if align == 'slam':                     # v71: localizer 2 untouched; this finds and holds saved -> map
            extra.append(ExecuteProcess(cmd=['python3', os.path.join(HERE, 'map_align.py'), '--ros-args',
                                             '-r', '__node:=map_align', '-p', 'saved_map:=' + name],
                                        output='screen', name='map_align'))
    lidar_input = lidar_input or 'both'
    args = dict(DRIVING, lidar_input=lidar_input, saved_map=name if align == 'fit' else '', gps=get('gps'),
                foxglove_readonly=get('foxglove_readonly'))
    args['rc_yield'] = 'true' if name and get('navigator') == 'true' and get('drive') == 'true' else 'false'
    for k in ('drive', 'navigator', 'foxglove_readonly'):
        if get(k) not in ('true', 'false'):
            raise RuntimeError('%s must be true or false.' % k)
    if name and get('navigator') == 'true':
        speed = float(get('top_speed'))
        if get('planner') not in ('ours', 'nav2'):
            raise RuntimeError('planner must be ours or nav2.')
        nav2 = []
        if get('planner') == 'nav2':
            missing = [pkg for pkg in ('nav2_planner', 'nav2_smac_planner', 'nav2_costmap_2d', 'nav2_lifecycle_manager')
                       if not installed(pkg)]
            if missing:
                raise RuntimeError('planner:=nav2 needs %s, not installed in this container. Nothing was started. Install with: '
                                   'apt install %s' % (', '.join(missing), ' '.join('ros-jazzy-' + m.replace('_', '-') for m in missing)))
            from launch_ros.actions import Node
            params = os.path.join(HERE, 'config', 'nav2_planner.yaml')
            if frame != 'map':                  # the costmap lives in the saved map's frame
                text = open(params).read().replace('global_frame: map', 'global_frame: ' + frame)
                params = '/tmp/team3_nav2_planner_%s.yaml' % frame
                with open(params, 'w') as f:
                    f.write(text)
            nav2 = [Node(package='nav2_planner', executable='planner_server', name='planner_server', namespace='godspeed',
                         output='screen', parameters=[params]),
                    Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name='lifecycle_manager_planner',
                         namespace='godspeed', output='screen', parameters=[params])]
        if get('plan_on') not in ('cost', 'lidar'):
            raise RuntimeError('plan_on must be cost (all layers) or lidar (walls only).')
        if not 0.2 <= speed <= 4.0:
            raise RuntimeError('top_speed must be between 0.2 and 4 m/s.')
        extra += [ExecuteProcess(cmd=['python3', os.path.join(HERE, 'people.py')], output='screen', name='people'),
                  ExecuteProcess(cmd=['python3', os.path.join(HERE, 'navigator_node.py'), '--ros-args', '-p', 'saved_map:=' + name, '-p', 'plan_layer:=' + get('plan_on'), '-p', 'wait_located:=true', '-p', 'route_from:=' + get('planner'),
                                      '-p', 'frame:=' + frame, '-p', 'fit_status_topic:=' + ('/map_align/status' if align == 'slam' else '/lidar_fit/status'),
                                      '-p', 'drive:=' + get('drive'), '-p', 'need_rc:=' + get('drive'), '-p', 'top_speed:=%.2f' % speed],
                                 output='screen', name='navigator')]
        extra += nav2
        print('NAVIGATOR: %s, top speed %.1f m/s. Goal: %s.' % (
            'DRIVING THE CAR on /drive' if get('drive') == 'true' else 'preview only, the car does not move', speed,
            'click in Foxglove (ANYONE on this network can publish to the car)' if get('foxglove_readonly') == 'false'
            else 'from a terminal (Foxglove is read-only)'), flush=True)
    elif get('drive') == 'true':
        raise RuntimeError('drive:=true needs a saved map (map:=<name>) and the navigator. Nothing was started.')
    print('OPERATION MODE: %s, LiDAR input %s. Nothing is recorded.%s' % (
        'on the saved map ' + name if name else 'no saved map', lidar_input,
        ' Localizer 2 as when mapping; map_align.py places its map on the saved one. Foxglove display frame: saved.'
        if frame == 'saved' else ''), flush=True)
    return [IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(HERE, 'godspeed.launch.py')),
                                     launch_arguments=args.items())] + extra


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('map', default_value=''),
        DeclareLaunchArgument('lidar_input', default_value=''),      # empty = fit with a map, both without
        DeclareLaunchArgument('gps', default_value='auto'),
        DeclareLaunchArgument('navigator', default_value='true'),
        DeclareLaunchArgument('drive', default_value='false'),
        DeclareLaunchArgument('top_speed', default_value='1.0'),
        DeclareLaunchArgument('plan_on', default_value='cost'),
        DeclareLaunchArgument('planner', default_value='nav2'),
        DeclareLaunchArgument('align', default_value='slam'),       # v71: slam (localizer 2 + map_align) | fit (v56-v70)      # v67: Nav2 by default
        DeclareLaunchArgument('foxglove_readonly', default_value='true'),
        OpaqueFunction(function=setup),
    ])
