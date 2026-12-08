#!/usr/bin/env python3
"""
lidar_fit.py - localizer2's LiDAR input by fitting 12 m snapshots, in place of slam_toolbox's pose.   (new in v49)

    /scan_filtered + /odometry/local (wheels + gyro) + TF map -> odom (localizer2's present estimate)
        -> /lidar_fit/pose   geometry_msgs/PoseWithCovarianceStamped, frame map: where the car is NOW,
                             sent only when a snapshot fitted clearly. ekf_map takes it as pose0.
        -> /lidar_fit/map    nav_msgs/OccupancyGrid, 10 cm: the walls as the snapshots placed them
                             (a preview for Foxglove; slam_toolbox's /map no longer lines up with the car
                             when its own heading wanders)

Started by localizer2.launch.py and replay.launch.py with lidar_input:=fit. Settings: lidar_fit in
config/map_filter.yaml. The method is map_core.LiveFit (the same as map_make.py's, but using only the past).

Why: on plaza2 (7 Dec) slam_toolbox's heading jumped 3 to 8 deg from one scan to the next, 250 times,
while the gyro said the car did not turn; ekf_map trusted it and the walls came out doubled. Streamed
through this method, the same drive put 76 % of a revisit's LiDAR points on the first visit's walls,
against 55 % with slam_toolbox's pose. Not yet run on the car: replay plaza2 first.

Each correction is applied to the latest wheels + gyro position before it is sent, so the time it
took to fit (0.2 to 0.7 s) does not drag the car back to where it was.

WITH A SAVED MAP (operation mode, v56): the car starts LOST, wherever it stands, and finds itself:
    by driving   every 4 m driven, the last 8 m of LiDAR is searched for over the WHOLE saved map; when two
                 searches 4 m apart agree, the car is found. Tried on plaza2's drive on plaza5's map from 8
                 starts: found after 8 to 12 m every time, within 0.12 m and 0.9 deg.
    by a click   Foxglove 3D panel, "Publish 2D pose estimate" (/initialpose): click where the car stands and
                 drag the way it faces. The LiDAR's view of the last second refines the click when it fits
                 clearly (tried: 18 of 47 clicks up to 2 m / 20 deg off, refined to 0.07 m median, worst
                 0.28 m); otherwise the click is taken as given and the next fits correct it. A click also
                 re-places a car that is lost later.
    /lidar_fit/located   std_msgs/Bool, latched: false while lost. The navigator waits for true.
    /lidar_fit/status    text, once a second.
When found, the position is sent 5 times over a second so that ekf_map moves the car there at once.
"""
import math
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import map_core as mc                                   # noqa: E402


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def stamp_s(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def main():
    import rclpy
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import Bool, String
    from nav_msgs.msg import OccupancyGrid, Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import LaserScan
    from tf2_ros import Buffer, TransformListener

    class LidarFit(Node):
        def __init__(self):
            super().__init__('lidar_fit')
            p = lambda name, value: self.declare_parameter(name, value).value
            self.map_frame, self.odom_frame = p('map_frame', 'map'), p('odom_frame', 'odom')
            self.xy_std, self.yaw_std = float(p('xy_std', 0.10)), math.radians(float(p('yaw_std_deg', 1.0)))
            self.threaded = bool(p('threaded', True))
            self.fitter = mc.LiveFit(every=float(p('every', 4.0)), back=float(p('back', 12.0)),
                                     max_range=float(p('max_range', 10.0)), min_score=float(p('min_score', 0.30)),
                                     min_distinct=float(p('min_distinct', 1.12)))
            saved = p('saved_map', '')
            if saved:                                    # operation mode: fit onto a saved map's walls
                import map_save
                d = map_save.load(os.path.join(p('maps_dir', map_save.DEFAULT_DIR), saved))
                rows, cols = np.nonzero(d['lidar'] >= 65)
                res, origin = float(d['resolution']), d['origin']
                walls = np.column_stack([origin[0] + (cols + 0.5) * res, origin[1] + (rows + 0.5) * res])
                self.fitter.seed(walls, float(p('first_window_m', 3.0)), float(p('first_window_deg', 10.0)))
                self.get_logger().info('Fitting onto the saved map "%s" (%d wall cells). The car is LOST until it finds '
                                       'itself: drive it 8 to 20 m by RC past walls, or click where it stands in Foxglove '
                                       '(Publish 2D pose estimate).' % (saved, len(walls)))
            self.lock = threading.Lock()                 # odometry and scans
            self.pieces_lock = threading.Lock()          # the fitter's pieces (worker and map preview)
            self.worker = None
            self.latest = None                           # (stamp msg, t, x, y, yaw) of the newest odometry
            self.timing = []
            self.told = set()
            self.tf = Buffer()
            self.listener = TransformListener(self.tf, self)
            self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, p('pose_out', '/lidar_fit/pose'), 5)
            self.map_pub = self.create_publisher(OccupancyGrid, p('map_out', '/lidar_fit/map'), 1)
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
            self.located_pub = self.create_publisher(Bool, p('located_out', '/lidar_fit/located'), latched)
            self.status_pub = self.create_publisher(String, p('status_out', '/lidar_fit/status'), 2)
            self.was_located = None
            self.settle_until = 0.0                      # located only once ekf_map has had the repeats
            self.correction_now = None                   # the last correction sent (for the repeats)
            self.create_subscription(PoseWithCovarianceStamped, p('click_in', '/initialpose'), self.on_click, 2)
            self.create_timer(1.0, self.status)
            self.create_subscription(Odometry, p('odom_in', '/odometry/local'), self.on_odom, 50)
            self.create_subscription(LaserScan, p('scan_in', '/scan_filtered'), self.on_scan, qos_profile_sensor_data)
            self.create_timer(0.2, self.tick)
            self.create_timer(float(p('map_every_s', 5.0)), self.publish_map)
            self.create_timer(30.0, self.report)
            self.get_logger().info('LiDAR fitting for localizer2: a %.0f m snapshot every %.0f m driven, laid onto the '
                                   'map so far. Sends a position only when it fits clearly.' % (self.fitter.back, self.fitter.every))

        def once(self, key, text):
            if key not in self.told:
                self.told.add(key)
                self.get_logger().warn(text)

        def on_odom(self, msg):
            p = msg.pose.pose
            t = stamp_s(msg.header.stamp)
            with self.lock:
                self.fitter.add_odom(t, p.position.x, p.position.y, yaw_of(p.orientation))
                self.latest = (msg.header.stamp, t, p.position.x, p.position.y, yaw_of(p.orientation))

        def on_scan(self, msg):
            with self.lock:
                self.fitter.add_scan(stamp_s(msg.header.stamp), msg.ranges, msg.angle_min, msg.angle_increment)

        def map_from_odom(self):
            """localizer2's present map <- odom correction (x, y, turn), or None before ekf_map publishes it."""
            try:
                if not self.tf.can_transform(self.map_frame, self.odom_frame, Time()):
                    return None
                t = self.tf.lookup_transform(self.map_frame, self.odom_frame, Time()).transform
                return np.array([t.translation.x, t.translation.y, yaw_of(t.rotation)])
            except Exception:
                return None

        def tick(self):
            if self.worker is not None and self.worker.is_alive():
                return
            with self.lock:
                if not self.fitter.due():
                    return
                snap = self.fitter.snapshot()
            if snap is None:
                return
            corr = self.map_from_odom()
            if corr is None:
                self.once('tf', 'No %s -> %s yet (is ekf_map running?): fitting against the odom frame meanwhile.'
                          % (self.map_frame, self.odom_frame))
                corr = np.zeros(3)
            if self.threaded:
                self.worker = threading.Thread(target=self.work, args=(snap, corr), daemon=True)
                self.worker.start()
            else:
                self.work(snap, corr)

        def work(self, snap, corr):
            t0 = time.monotonic()
            with self.pieces_lock:
                res = self.fitter.fit(snap, corr)
            self.timing.append(time.monotonic() - t0)
            if res.get('relost'):
                self.get_logger().warn('LOST AGAIN: no snapshot has fitted onto the saved map for %.0f m. Searching the whole '
                                       'map again; the navigator stops until the car is found.' % self.fitter.lost_after)
            if not res['fitted']:
                if self.fitter.seeded and not self.fitter.lost and res.get('why'):     # v70: say why, to learn where it fails
                    self.get_logger().info('no fit at x %.1f, y %.1f (%.0f m since the last one): %s'
                                           % (res['pose'][0], res['pose'][1], self.fitter.since, res['why']))
                return
            if res.get('found'):
                self.get_logger().info('FOUND on the saved map by driving: x %.2f, y %.2f, facing %.0f deg (after %d searches).'
                                       % (res['pose'][0], res['pose'][1], math.degrees(res['pose'][2]), self.fitter.searches))
                self.send_repeated(res['correction'])
            else:
                self.send(res['correction'])

        def on_click(self, msg):
            if msg.header.frame_id not in (self.map_frame, ''):
                self.get_logger().warn('Click ignored: it was given in the frame "%s"; set the Foxglove 3D panel\'s display '
                                       'frame to %s.' % (msg.header.frame_id, self.map_frame))
                return
            if not self.fitter.seeded:
                self.get_logger().warn('Click ignored: there is no saved map to place the car on (map:=<name>).')
                return
            q = msg.pose.pose
            guess = np.array([q.position.x, q.position.y, yaw_of(q.orientation)])
            with self.lock:
                if self.latest is None:
                    self.get_logger().warn('Click ignored: no wheels + gyro position yet.')
                    return
                odom_now = np.array(self.latest[2:])
                snap = self.fitter.snapshot(seconds=1.0)
            with self.pieces_lock:
                res = self.fitter.place(guess, odom_now, snap)
            p = res['pose']
            self.get_logger().info('PLACED by a click at x %.2f, y %.2f, facing %.0f deg: %s.'
                                   % (p[0], p[1], math.degrees(p[2]), 'refined by the LiDAR (%.0f %% of its view on the walls)'
                                      % (100 * res['score']) if res['refined'] else 'taken as clicked (the LiDAR view did not fit '
                                      'clearly near it); the next fits correct it'))
            self.send_repeated(res['correction'])

        def send_repeated(self, correction, times=5, gap=0.2):
            self.settle_until = time.monotonic() + times * gap + 0.3
            def go():
                for _ in range(times):
                    self.send(correction)
                    time.sleep(gap)
            threading.Thread(target=go, daemon=True).start()

        def send(self, correction):
            self.correction_now = correction
            with self.lock:
                if self.latest is None:
                    return
                stamp, _, x, y, yaw = self.latest
            now = mc.apply(correction, np.array([x, y, yaw]))
            m = PoseWithCovarianceStamped()
            m.header.stamp, m.header.frame_id = stamp, self.map_frame
            m.pose.pose.position.x, m.pose.pose.position.y = float(now[0]), float(now[1])
            m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(now[2] / 2.0), math.cos(now[2] / 2.0)
            cov = [0.0] * 36
            cov[0] = cov[7] = self.xy_std ** 2
            cov[14] = cov[21] = cov[28] = 1e6
            cov[35] = self.yaw_std ** 2
            m.pose.covariance = cov
            self.pose_pub.publish(m)

        def status(self):
            f = self.fitter
            located = not f.lost and time.monotonic() > self.settle_until
            if located != self.was_located:
                self.located_pub.publish(Bool(data=located))
                self.was_located = located
            if not f.seeded:
                text = 'LIDAR FIT: no saved map; fitting onto the map made so far'
            elif not located and not f.lost:
                text = 'FOUND on the saved map, settling: localizer2 is moving the car there'
            elif f.lost:
                text = ('LOST on the saved map: %.0f m driven, %d whole-map searches%s. Drive by RC past walls, or click '
                        'the car\'s place (Publish 2D pose estimate).' % (f.driven(), f.searches,
                                                                          ', one possible place found' if f.candidate else ''))
            else:
                text = 'ON THE SAVED MAP (found by %s): %d snapshots fitted' % (f.found_by, f.fitted)
            self.status_pub.publish(String(data=text))

        def publish_map(self):
            with self.pieces_lock:
                got = self.fitter.walls()
            if got is None:
                return
            data, x0, y0 = got
            g = OccupancyGrid()
            g.header.stamp = self.get_clock().now().to_msg()
            g.header.frame_id = self.map_frame
            g.info.resolution = 0.10
            g.info.height, g.info.width = data.shape
            g.info.origin.position.x, g.info.origin.position.y = float(x0), float(y0)
            g.info.origin.orientation.w = 1.0
            g.data = data.reshape(-1).tolist()
            self.map_pub.publish(g)

        def report(self):
            f = self.fitter
            if not f.pieces:
                self.get_logger().info('LiDAR fitting: %.0f m driven, no snapshot yet (one every %.0f m after the first %.0f m).'
                                       % (f.driven(), f.every, f.back))
                return
            slow = max(self.timing[-20:]) if self.timing else 0.0
            self.get_logger().info('LiDAR fitting: %d snapshots, %d tried against the map, %d fitted; slowest recent fit %.2f s.'
                                   % (len(f.pieces), f.tried, f.fitted, slow))
            if slow > 2.0:
                self.once('slow', 'Fitting takes over 2 s: at speed the snapshots fall behind (raise every, or lower max_range).')

    rclpy.init()
    node = LidarFit()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
