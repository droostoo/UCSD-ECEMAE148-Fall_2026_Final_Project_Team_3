#!/usr/bin/env python3
"""
trajectory_logger.py - write down where a setup thinks the car is, during a replay.

Ten times a second it looks up the car's position from the wheels (odom -> base_link)
and on the map (map -> base_link) and adds a row to <out>/trajectory.csv. Every map
that arrives on /map is saved as <out>/map.png. When the recording's timestamps stop
advancing for 5 s it prints a summary and exits, which ends replay.launch.py.

Started by replay.launch.py. It runs on the computer's own clock (not the
recording's), so it can tell when the recording has finished.
"""
import argparse
import csv
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))
FRAMES = ('odom', 'map')
COLUMNS = ['wall_s'] + [f'{f}_{c}' for f in FRAMES for c in ('t', 'x', 'y', 'yaw_deg')]


def yaw_deg(q):
    return math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))


def row_for(wall_s, poses):
    """poses: {frame: (t, x, y, yaw_deg)} -> one CSV row, blanks for a missing frame."""
    row = [f'{wall_s:.2f}']
    for f in FRAMES:
        if f in poses:
            t, x, y, yaw = poses[f]
            row += [f'{t:.3f}', f'{x:.4f}', f'{y:.4f}', f'{yaw:.2f}']
        else:
            row += ['', '', '', '']
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--idle', type=float, default=5.0, help='s without new data = recording ended')
    ap.add_argument('--start-timeout', type=float, default=90.0)
    ap.add_argument('--save-map', default='', help='folder: at the end, save the map and its layers there (map_save.py format)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    import rclpy
    from rclpy.node import Node
    from rclpy.time import Time
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from tf2_ros import Buffer, TransformListener
    from nav_msgs.msg import OccupancyGrid

    sys.path.insert(0, HERE)
    from save_map import grid_to_image, map_stats

    class Logger(Node):
        def __init__(self):
            super().__init__('trajectory_logger')
            self.buf = Buffer()
            self.tl = TransformListener(self.buf, self)
            self.file = open(os.path.join(a.out, 'trajectory.csv'), 'w', newline='')
            self.csv = csv.writer(self.file)
            self.csv.writerow(COLUMNS)
            self.t0 = time.monotonic()
            self.last_stamp = None
            self.last_change = None
            self.rows = 0
            self.maps = 0
            self.map_stats = None
            self.done = False
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.VOLATILE)
            self.create_subscription(OccupancyGrid, '/map', self.on_map, qos)
            self.layers = {}
            if a.save_map:
                for key, topic in (('terrain', '/terrain/grid'), ('depth', '/camera/obstacle_grid'),
                                   ('profile', '/camera/profile_grid')):
                    self.create_subscription(OccupancyGrid, topic, lambda m, k=key: self.layers.__setitem__(k, m), 2)
            self.create_timer(0.1, self.tick)
            self.get_logger().info(f'logging to {a.out}')

        def on_map(self, m):
            import cv2
            self.layers['map'] = m
            cv2.imwrite(os.path.join(a.out, 'map.png'),
                        grid_to_image(m.data, m.info.width, m.info.height, 4))
            self.map_stats = dict(map_stats(m.data), resolution=m.info.resolution,
                                  origin_x=m.info.origin.position.x,
                                  origin_y=m.info.origin.position.y)
            self.maps += 1

        def tick(self):
            now = time.monotonic()
            poses = {}
            for f in FRAMES:
                try:
                    t = self.buf.lookup_transform(f, 'base_link', Time())
                except Exception:
                    continue
                stamp = t.header.stamp.sec + t.header.stamp.nanosec * 1e-9
                tr = t.transform.translation
                poses[f] = (stamp, tr.x, tr.y, yaw_deg(t.transform.rotation))
            newest = max((p[0] for p in poses.values()), default=None)
            if newest is not None and newest != self.last_stamp:
                self.last_stamp, self.last_change = newest, now
                self.csv.writerow(row_for(now - self.t0, poses))
                self.rows += 1
                if self.rows % 50 == 0:
                    self.file.flush()
            if self.last_change is None:
                if now - self.t0 > a.start_timeout:
                    self.get_logger().error('No position data arrived. Is the recording playing?')
                    self.done = True
            elif now - self.last_change > a.idle:
                self.done = True

        def finish(self):
            self.file.close()
            with open(os.path.join(a.out, 'map_stats.txt'), 'w') as f:
                for k, v in (self.map_stats or {}).items():
                    f.write(f'{k}: {v}\n')
            self.get_logger().info(
                f'Recording finished: {self.rows} positions, {self.maps} maps saved in {a.out}')
            if a.save_map and 'map' in self.layers:
                import map_save
                lines = map_save.write(a.save_map, **map_save.layers_from(
                    self.layers['map'], self.layers.get('terrain'), self.layers.get('depth'), self.layers.get('profile')))
                print('\n'.join(['', 'MAP SAVED in ' + a.save_map] + ['  ' + l for l in lines]), flush=True)
            elif a.save_map:
                print('\nNO MAP SAVED: no /map arrived during the replay.', flush=True)

    rclpy.init()
    node = Logger()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        node.finish()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
