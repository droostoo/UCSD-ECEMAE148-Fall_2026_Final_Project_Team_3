#!/usr/bin/env python3
"""
map_play.py - put a saved map back on the air with no car running.               (new in v41)

    python3 map_play.py <name>                       the map saved by map_save.py <name>
    python3 map_play.py <name> --x 1.0 --y 0.5 --yaw-deg 90      and a pretend car standing there
    python3 map_play.py <name> --no-car              the map only

Publishes, as the running car would:
    /map            the LiDAR map
    /terrain/grid   the terrain cost layer (if it was saved)
    /camera/obstacle_grid   the depth camera's obstacles (if saved)
    /camera/profile_grid    the depth camera's ramps, steps and drops (if saved; coding in depth_terrain.py)
    TF map -> odom -> base_link    a car standing still at --x --y --yaw-deg (default 0, 0, 0)
so a route planner (Nav2's planner, navigator_node.py) can be given a goal and plan on the real
map from a desk. Foxglove shows it like the live car: start the bridge alongside with
    ros2 run foxglove_bridge foxglove_bridge

DO NOT run it while the car's launch is running: both would publish /map and the car's position.
It checks for that and refuses.
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import map_save


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('name')
    ap.add_argument('--dir', default=map_save.DEFAULT_DIR)
    ap.add_argument('--x', type=float, default=0.0)
    ap.add_argument('--y', type=float, default=0.0)
    ap.add_argument('--yaw-deg', type=float, default=0.0)
    ap.add_argument('--no-car', action='store_true')
    ap.add_argument('--frame', default='map', help='frame of the grids (v71: godspeed_drive uses saved)')
    ap.add_argument('--cost', action='store_true', help='send the COMBINED COST on /map (LiDAR + terrain + depth, 0..100) '
                                                        'instead of the LiDAR map: what a Nav2 static layer should plan on')
    ap.add_argument('--prefix', default='', help='e.g. /saved: publish under /saved/... beside a running car '
                                                 '(godspeed_drive.launch.py); no pretend car, no check for a running launch')
    a = ap.parse_args()
    folder = os.path.join(a.dir, a.name)
    if not os.path.exists(os.path.join(folder, 'layers.npz')):
        sys.exit('No saved map in %s (map_save.py %s makes one).' % (folder, a.name))
    d = map_save.load(folder)

    import array

    import rclpy
    from geometry_msgs.msg import TransformStamped
    from nav_msgs.msg import OccupancyGrid
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from tf2_ros import StaticTransformBroadcaster

    rclpy.init()
    node = Node('map_play')
    for _ in range(6):                                     # give the network 3 s to show what is already running
        rclpy.spin_once(node, timeout_sec=0.5)
    if not a.prefix and (node.count_publishers('/map') > 0 or node.count_publishers('/odometry/local') > 0):
        node.destroy_node()
        rclpy.shutdown()
        sys.exit('Something is already publishing /map or the car\'s position: the car\'s launch is running. '
                 'Stop it first; map_play.py is for when the car is not.')
    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)

    def grid_msg(rows, res, origin):
        g = OccupancyGrid()
        g.header.stamp, g.header.frame_id = node.get_clock().now().to_msg(), a.frame
        g.info.resolution = float(res)
        g.info.height, g.info.width = rows.shape
        g.info.origin.position.x, g.info.origin.position.y = float(origin[0]), float(origin[1])
        g.info.origin.orientation.w = 1.0
        g.data = array.array('b', np.ascontiguousarray(rows, np.int8).tobytes())
        return g

    first = d['cost'] if a.cost and 'cost' in d else d['lidar']
    pubs = [(node.create_publisher(OccupancyGrid, a.prefix + '/map', latched), grid_msg(first, d['resolution'], d['origin']))]
    said = ('COMBINED COST on /map, %d x %d cells' if first is not d['lidar'] else 'LiDAR map %d x %d cells') % d['lidar'].shape[::-1]
    if d['terrain_raw'].size:
        pubs.append((node.create_publisher(OccupancyGrid, a.prefix + '/terrain/grid', latched),
                     grid_msg(d['terrain_raw'], d['terrain_resolution'], d['terrain_origin'])))
        said += ', terrain layer'
    if 'depth_raw' in d and d['depth_raw'].size:
        pubs.append((node.create_publisher(OccupancyGrid, a.prefix + '/camera/obstacle_grid', latched),
                     grid_msg(d['depth_raw'], d['depth_resolution'], d['depth_origin'])))
        said += ', depth obstacles'
    if 'profile_raw' in d and d['profile_raw'].size:
        pubs.append((node.create_publisher(OccupancyGrid, a.prefix + '/camera/profile_grid', latched),
                     grid_msg(d['profile_raw'], d['profile_resolution'], d['profile_origin'])))
        said += ', slopes and drops'
    for pub, msg in pubs:
        pub.publish(msg)
    if a.prefix and 'cost' in d:                           # the combined cost, for a planner
        pubs.append((node.create_publisher(OccupancyGrid, a.prefix + '/cost', latched), grid_msg(d['cost'], d['resolution'], d['origin'])))
        pubs[-1][0].publish(pubs[-1][1])
        said += ', combined cost'
    if not a.no_car and not a.prefix:
        tf = StaticTransformBroadcaster(node)
        out = []
        for parent, child, x, y, yaw in (('map', 'odom', 0.0, 0.0, 0.0),
                                         ('odom', 'base_link', a.x, a.y, math.radians(a.yaw_deg))):
            t = TransformStamped()
            t.header.stamp, t.header.frame_id, t.child_frame_id = node.get_clock().now().to_msg(), parent, child
            t.transform.translation.x, t.transform.translation.y = float(x), float(y)
            t.transform.rotation.z, t.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            out.append(t)
        tf.sendTransform(out)
        said += '; a car standing at x %.2f, y %.2f, facing %.0f deg' % (a.x, a.y, a.yaw_deg)
    print('Playing %s: %s. Ctrl-C to stop.' % (a.name, said), flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
