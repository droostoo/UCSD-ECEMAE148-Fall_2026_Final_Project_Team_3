#!/usr/bin/env python3
"""
map_build.py - build a map with all its layers from a recording, with no car.     (new in v42)

    python3 map_build.py <recording> <name>
    python3 map_build.py /home/projects/bags/plaza2 plaza_v2
    python3 map_build.py /home/projects/bags/plaza2 plaza_v2 --loop-search 12 --rate 2

STOP THE CAR'S LAUNCH FIRST (it refuses to start otherwise). It takes as long as the recording
(or half as long with --rate 2: see below).

The recording's raw sensor data is played back through the same programs the car runs:
    LiDAR scans, wheels, gyro   ->  SLAM and the two filters   ->  the LiDAR map, and where the car was
    /terrain/labels             ->  terrain_map.py             ->  the terrain layer
    depth pictures              ->  obstacle_grid.py           ->  the depth layer (low obstacles)
and when the recording ends, everything is saved to /home/projects/maps/<name>/ in map_save.py's
format: lidar.pgm + lidar.yaml (standard ROS map), layers.npz (every layer + a combined cost),
picture.png (to look at). map_play.py <name> then puts it on the air for a route planner.

Because nothing is taken from what the car worked out while driving, settings can be changed and
the same drive built again:
    --loop-search M   how far (metres) SLAM looks for a place it has been before. Default here 10.
                      The car runs with 3 (config/slam.yaml), which is too little for a loop of
                      100 m or more: the ends of the loop are then never joined and walls come
                      out double.
    --loop-window M   how far (metres, full width) SLAM slides the new scan over the old ones
                      when it tries to join a loop. Default: twice --loop-search, so anything
                      it finds it can also reach. The car runs with 8 (4 m to each side). plaza_v2
                      (search 8, window 8) still had walls 4 to 6 m apart: at or past that reach.
                      Wider costs computing time on every attempt.
    --gps             let GPS join the map filter, as on the car. Default: left out, so every
                      layer is placed by SLAM + wheels + gyro and lines up with the LiDAR map.
    --profile P       slam_toolbox profile of replay.launch.py (default | tuned | tight | loose | gyro)
                      gyro = hold SLAM's heading to the gyroscope's: a scan may be turned 3 deg
                      at most to fit (20 without it). For open ground where scan matching gets
                      the heading wrong, as on plaza2. Needs /imu/data in the recording.
    --rate R          play the recording R times as fast (default 1 = as it was driven). 2 halves
                      the wait. AN EXPERIMENT, NOT TESTED ON THE CAR: SLAM here takes the newest
                      scan whenever it is free, so if the Pi cannot keep up at the higher speed
                      it uses fewer scans and the map can come out worse. Compare picture.png
                      with a build at 1 before trusting it.
    --no-layers       LiDAR map only
    --no-foxglove     do not start the Foxglove bridge (it is view-only, port 8765, to watch the build)

Positions are worked out in order of time, as on the car: a layer painted before a loop is joined
keeps the drift it had then. A build that corrects earlier positions afterwards is not written yet.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def topics_in(bag):
    import yaml
    with open(os.path.join(bag, 'metadata.yaml')) as f:
        info = yaml.safe_load(f)['rosbag2_bagfile_information']
    return {t['topic_metadata']['name']: t['message_count'] for t in info['topics_with_message_count']}, \
        info['duration']['nanoseconds'] * 1e-9


def window(a):
    """the loop window in metres (full width): given, or twice the loop search."""
    return a.loop_window if getattr(a, 'loop_window', None) else 2.0 * a.loop_search


def plan(bag, name, a, topics):
    """-> (launch arguments, lines saying what will be built)."""
    need = [t for t in ('/scan', '/odom') if not topics.get(t)]
    if need:
        raise SystemExit('The recording has no %s: nothing to build a map from.' % ' or '.join(need))
    imu = bool(topics.get('/imu/data'))
    args = ['bag:=' + bag, 'setup:=slam_ekf', 'wheel_model:=true', 'imu:=' + ('true' if imu else 'false'),
            'name:=build_' + name, 'save_as:=' + name, 'slam_profile:=' + a.profile,
            'loop_search:=%g' % a.loop_search, 'loop_window:=%g' % window(a), 'gps:=' + ('auto' if a.gps else 'false'),
            'layers:=' + ('false' if a.no_layers else 'true'), 'foxglove:=' + ('false' if a.no_foxglove else 'true'),
            'rate:=%g' % a.rate]
    lines = ['LiDAR map: yes (%d scans), SLAM joining loops within %g m, sliding up to %g m to each side'
             % (topics['/scan'], a.loop_search, window(a) / 2),
             'gyro: ' + ('yes' if imu else 'NO /imu/data in the recording: the wheels give the turn rate')]
    for label, topic in (('terrain layer', '/terrain/labels'), ('depth layer', '/oak/stereo/image_raw')):
        n = topics.get(topic, 0)
        lines.append('%s: %s' % (label, 'left out (--no-layers)' if a.no_layers else
                                 ('yes (%d pictures)' % n if n else 'NO %s in the recording' % topic)))
    lines.append('GPS: ' + ('joins if the recording has /fix' if a.gps else 'left out'))
    if a.profile == 'gyro':
        if not imu:
            raise SystemExit('--profile gyro needs /imu/data in the recording: without the gyro the given heading '
                             'comes from the wheels, and holding SLAM to that would make the map worse.')
        lines.append('HEADING: held to the gyro (a scan may be turned 3 deg at most to fit, not 20)')
    if a.rate != 1.0:
        lines.append('SPEED: played %g times as fast. Experiment: if the Pi cannot keep up, SLAM uses fewer '
                     'scans. Compare the result with a build at 1.' % a.rate)
    return args, lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('recording')
    ap.add_argument('name')
    ap.add_argument('--loop-search', type=float, default=10.0)
    ap.add_argument('--loop-window', type=float, default=None)
    ap.add_argument('--gps', action='store_true')
    ap.add_argument('--profile', default='default')
    ap.add_argument('--rate', type=float, default=1.0)
    ap.add_argument('--no-layers', action='store_true')
    ap.add_argument('--no-foxglove', action='store_true')
    ap.add_argument('--dry-run', action='store_true', help='say what would be built and stop')
    a = ap.parse_args(argv)
    bag = os.path.abspath(a.recording.rstrip('/'))
    if not os.path.exists(os.path.join(bag, 'metadata.yaml')):
        sys.exit('No recording at %s (a folder made by ros2 bag record).' % bag)
    if not a.name.replace('_', '').replace('-', '').isalnum():
        sys.exit('The name may hold letters, digits, - and _ only.')
    if not 1.0 <= window(a) <= 40.0:
        sys.exit('The loop window (--loop-window, or twice --loop-search) must be between 1 and 40 m.')
    if not 0.25 <= a.rate <= 4.0:
        sys.exit('--rate must be between 0.25 and 4.')
    topics, seconds = topics_in(bag)
    args, lines = plan(bag, a.name, a, topics)
    print('Building map "%s" from %s (%.0f s of driving: this takes about %.0f s).' % (a.name, bag, seconds, seconds / a.rate + 20))
    print('\n'.join('  ' + l for l in lines))
    print('Result: /home/projects/maps/%s/   (picture.png to look at; map_play.py %s to plan on it)' % (a.name, a.name))
    if a.dry_run:
        return 0

    import rclpy
    from rclpy.node import Node
    rclpy.init()
    node = Node('map_build_check')
    for _ in range(6):
        rclpy.spin_once(node, timeout_sec=0.5)
    running = node.count_publishers('/odom') + node.count_publishers('/scan') + node.count_publishers('/map')
    node.destroy_node()
    rclpy.shutdown()
    if running:
        sys.exit('\nThe car\'s launch (or another replay) is running: stop it first. Both would publish the same topics.')
    print('')
    os.execvp('ros2', ['ros2', 'launch', os.path.join(HERE, 'replay.launch.py')] + args)


if __name__ == '__main__':
    sys.exit(main())
