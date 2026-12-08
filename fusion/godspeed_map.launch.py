"""
godspeed_map.launch.py - MAPPING MODE: drive an area by hand and record everything a map is built from.   (new in v50)

    ros2 launch /home/projects/final_project/fusion/godspeed_map.launch.py name:=plaza3

One command instead of the launch plus a separate recording. It starts godspeed.launch.py set up for
mapping, and records to /home/projects/bags/<name>. It refuses to start if that recording exists
already, so a drive is never made without being recorded. Stop with Ctrl-C, then build the map:

    python3 /home/projects/final_project/fusion/map_make.py <name>

What mapping mode sets (driving mode will be a launch of its own, tuned for the opposite):
    teleop        true    you drive, with the transmitter
    localizer2    true    live position, for the preview in Foxglove only: the stored map's positions
                          are worked out afterwards by map_make.py from the raw recording
    terrain       true    the camera with the terrain network (labels are recorded)
    terrain_map   true    live preview of the terrain colours on the map. With the pack on (the default) the
                          pack sends that preview itself (/terrain/grid: where the camera has covered the
                          ground, by class) and terrain_map.py is left out to save the
                          Pi's time. In Foxglove: the 3D panel with /map and /terrain/grid is all that is needed.
    camera_grid   false   the live depth layers are off: map_make.py builds them from the recorded depth
                          pictures, and the Pi's time goes to recording without gaps. camera_grid:=true
                          switches the live preview on.
    floor_filter  true
    lidar_input   slam    localizer2's LiDAR input for the preview (slam | fit | both)
    gps           auto
    pack          false   true = also write the map pack (map_pack.py, v51): the pictures judged while driving and boiled
                          down to /home/projects/maps/<name>/pack.npz, so map_make.py <name> takes about a
                          minute. pack:=false leaves it out (the map is then built from the recording, 6 minutes).
Recorded: the raw sensors and the car's own positions, not the pictures for viewing: about
7 MB a second (5 GB for 12 minutes), nearly all of it the depth pictures.

How to drive for a good map: walking pace (about 1 m/s), smooth, no reversing; start and end in a
place already on an earlier map of the same area; drive past the same walls again when you can
(that is what holds the path together); keep people out of the first 3 m in front of the camera.
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

HERE = os.path.dirname(os.path.realpath(__file__))
BAGS = '/home/projects/bags'
MAPPING = {'teleop': 'true', 'localizer2': 'true', 'terrain': 'true', 'terrain_map': 'true',
           'camera': 'true', 'floor_filter': 'true'}
PASSED_ON = ('camera_grid', 'lidar_input', 'gps')
# With the pack running, two programs the map does not need are left out so the Pi keeps up (8 Dec: with
# everything on it ran at 91 % and Foxglove froze). terrain_map.py: the pack itself sends /terrain/grid.
# (imu_attitude.py stays on since v54: the map's ramps are judged with the car's recorded pitch.)
LIGHT = {'terrain_map': 'false'}
RECORD = [
    # what map_make.py reads
    '/scan', '/scan_filtered', '/odometry/local', '/odometry/map', '/odom', '/imu/data', '/slam/pose', '/fix',
    '/terrain/labels', '/terrain/camera_info', '/oak/stereo/image_raw', '/oak/stereo/camera_info',
    # what a replay (replay.launch.py) and the reports need besides
    '/tf_static', '/vel', '/odom/with_cov', '/gps/map_status', '/gps/map_pose', '/lidar_fit/pose',
    '/car/pitch_deg', '/car/roll_deg', '/oak/status',
    # one small colour picture stream, so a person can see what the camera saw
    '/oak/rgb/image_raw/compressed',
]


def setup(context):
    name = LaunchConfiguration('name').perform(context)
    if not name:
        raise RuntimeError('Give the recording a name:  godspeed_map.launch.py name:=plaza3')
    if not name.replace('_', '').replace('-', '').isalnum():
        raise RuntimeError('The name may hold letters, digits, - and _ only.')
    out = os.path.join(BAGS, name)
    if os.path.exists(out):
        raise RuntimeError('There is already a recording called %s (%s). Pick another name: nothing was started.' % (name, out))
    args = dict(MAPPING, **{k: LaunchConfiguration(k).perform(context) for k in PASSED_ON})
    if LaunchConfiguration('pack').perform(context) == 'true':
        args.update(LIGHT)                                   # the pack does the work of what is left out here
    print('MAPPING MODE: recording to %s. Afterwards:  python3 %s/map_make.py %s' % (out, HERE, name), flush=True)
    return [
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(HERE, 'godspeed.launch.py')),
                                 launch_arguments=args.items()),
        ExecuteProcess(cmd=['ros2', 'bag', 'record', '-o', out] + RECORD, output='screen', name='map_recording'),
    ] + ([ExecuteProcess(cmd=['python3', os.path.join(HERE, 'map_pack.py'), '--name', name],
                         output='screen', name='map_pack')] if LaunchConfiguration('pack').perform(context) == 'true' else [])


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('name', default_value=''),
        DeclareLaunchArgument('camera_grid', default_value='false'),
        DeclareLaunchArgument('lidar_input', default_value='slam'),
        DeclareLaunchArgument('gps', default_value='auto'),
        DeclareLaunchArgument('pack', default_value='false'),
        OpaqueFunction(function=setup),
    ])
