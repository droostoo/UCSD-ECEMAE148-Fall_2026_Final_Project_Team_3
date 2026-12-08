#!/usr/bin/env python3
"""
map_align.py - where localizer 2's map lies on a SAVED map: one shift and turn, held.        (new in v71)

Localizer 2 runs exactly as when mapping (slam_toolbox + the map filter): its own map frame, `map`, starts
wherever the car is switched on. The saved map has its own frame, `saved`. This node finds the shift + turn
between the two and publishes it as TF  saved -> map,  so  saved -> map -> odom -> base_link  gives the car
on the saved map at all times, as smooth and as good as localizer 2 itself. Nothing here can make the car
"lost": once found, the shift is HELD; checks only nudge it.

How it is found:
  - every LiDAR scan is put into localizer 2's map (TF map <- laser at that moment) and kept as 5 cm cells
    for 45 s: what the car has seen lately (at walking pace 30 to 45 m of it);
  - every few seconds that whole picture (out to 25 m round the car) is looked for on the saved map, every
    place and every turn (or only within a GPS circle, if the map has a GPS anchor - gps_anchor.py);
  - two looks in a row that agree (0.3 m, 2 deg) = found. A picture of 20 m or more of driving is very unlike
    any other place in the plaza; a 12 m snapshot (the old way) often was not.
  - or at once: Foxglove "Publish 2D pose estimate" (display frame `saved`) where the car is, dragged the
    way it faces; the LiDAR picture refines it if it fits clearly near the click.
After that, every few seconds the picture within 15 m of the car is fitted again in a small window
(0.6 m, 4 deg) and the shift moved 30 % of the way to it if it fits clearly (localizer 2 counts most): slow loop corrections in slam_toolbox's
map are followed; a failed check changes nothing.

Out:  TF saved -> map (20 Hz, once found)
      /map_align/status   text once a second: "ON THE SAVED MAP ..." or "FINDING THE SAVED MAP ..."
Settings: ros parameters below. Started by godspeed_drive.launch.py map:=<name>.
"""
import math
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import map_core as mc  # noqa: E402


def inverse(p):
    c, s = math.cos(p[2]), math.sin(p[2])
    return np.array([-(c * p[0] + s * p[1]), -(-s * p[0] + c * p[1]), -p[2]])


def compose1(a, b):
    return mc.compose(np.asarray(a, float), np.asarray(b, float)[None])[0]


class Aligner:
    """No ROS. Feed scan end points in localizer 2's map frame; ask where that frame lies on the saved map."""

    def __init__(self, walls, cell=0.05, look_reach=25.0, check_reach=15.0, min_points=400, min_extent=8.0,
                 accept_score=0.35, accept_distinct=1.15, agree_m=0.3, agree_deg=2.0,
                 check_score=0.30, check_distinct=1.10, check_xy=0.6, check_deg=4.0, nudge=0.3, keep_s=45.0):
        self.walls = np.asarray(walls, np.float64)
        self.cell, self.look_reach, self.check_reach = cell, look_reach, check_reach
        self.min_points, self.min_extent = min_points, min_extent
        self.accept = (accept_score, accept_distinct)
        self.agree = (agree_m, math.radians(agree_deg))
        self.check = (check_score, check_distinct, check_xy, check_deg)
        self.nudge = nudge
        self.recent = []                    # (time, cell keys) of the scans of the last keep_s seconds
        self.keep_s = keep_s                # older scans are dropped: localizer 2's frame drifts slowly, and an old
                                            # picture of the same place would smear the new one (tried: wheels + gyro
                                            # drifting 15 deg, 8 Dec: keeping everything lost the map after 60 m)
        self.T = None                       # saved <- map: (x, y, turn)
        self.candidate = None
        self.found_by = None
        self.looks = self.checks = self.checks_ok = 0
        self.hint = None                    # (x, y, radius) on the saved map, e.g. from GPS
        self.misses = 0                     # checks in a row with no clear fit
        self.relooks = 0
        self.last = ''

    # --- what has been seen ----------------------------------------------------------
    def add(self, xy, t):
        """Scan end points (n, 2) in localizer 2's map frame, seen at time t (s)."""
        if len(xy):
            k = np.floor(np.asarray(xy) / self.cell).astype(np.int64)
            self.recent.append((t, (k[:, 0] << 32) ^ (k[:, 1] & 0xffffffff)))
        while self.recent and self.recent[0][0] < t - self.keep_s:
            self.recent.pop(0)

    def seen(self, min_hits=2):
        """Cells seen at least min_hits times in the last keep_s seconds -> centres (n, 2)."""
        if not self.recent:
            return np.zeros((0, 2))
        keys, hits = np.unique(np.concatenate([k for _, k in self.recent]), return_counts=True)
        keys = keys[hits >= min_hits]
        ix = keys >> 32
        iy = (keys & 0xffffffff).astype(np.int64)
        iy = np.where(iy >= 2 ** 31, iy - 2 ** 32, iy)
        return (np.column_stack([ix, iy]) + 0.5) * self.cell

    # --- finding and checking ---------------------------------------------------------
    def look(self, car, replace=True):
        """car: the car's pose in localizer 2's map. One look over the saved map. -> T found now, or None.
        replace=False: only say what was found; the caller decides (a re-look while a shift is held)."""
        pts = self.seen()
        near = pts[np.hypot(pts[:, 0] - car[0], pts[:, 1] - car[1]) < self.look_reach] if len(pts) else pts
        if len(near) < self.min_points or np.ptp(near, axis=0).max() < self.min_extent:
            self.last = 'seen too little yet (%d cells over %.0f m)' % (len(near), np.ptp(near, axis=0).max() if len(near) else 0)
            return None
        cloud = mc.into_frame(car, near[:, 0], near[:, 1])
        walls = self.walls
        if self.hint is not None:
            walls = walls[np.hypot(walls[:, 0] - self.hint[0], walls[:, 1] - self.hint[1]) < self.hint[2] + self.look_reach]
        self.looks += 1
        r = mc.locate(walls, cloud)
        if r is None:
            self.candidate, self.last = None, 'no place found'
            return None
        pose = r[0]
        local = self.walls[np.hypot(self.walls[:, 0] - pose[0], self.walls[:, 1] - pose[1]) < self.look_reach + 2]
        fine = mc.match(mc.into_frame(pose, local[:, 0], local[:, 1]), cloud, np.zeros(3), 0.4, 2.0, 0.25,
                        res=0.05, half=self.look_reach) if len(local) > 100 else None
        if fine is not None and fine[1] >= 0.8 * r[1]:
            pose = compose1(pose, fine[0])
        if self.hint is not None and math.hypot(pose[0] - self.hint[0], pose[1] - self.hint[1]) > self.hint[2]:
            self.candidate, self.last = None, 'best place outside the GPS circle'
            return None
        T = compose1(pose, inverse(car))
        self.last = '%.0f %% of what was seen lands on the saved map, %.2f times better than elsewhere' % (100 * r[1], r[2])
        if r[1] < self.accept[0] or r[2] < self.accept[1]:
            self.candidate = None
            return None
        prev, self.candidate = self.candidate, T
        if prev is not None and math.hypot(*(prev[:2] - T[:2])) < self.agree[0] and abs(mc.wrap(prev[2] - T[2])) < self.agree[1]:
            self.candidate = None
            if replace:
                self.T, self.found_by = T, 'driving'
            return T
        return None

    def refine(self, car, T, win_xy, win_deg, step=0.5):
        """Fit what was seen within check_reach of the car near shift T. -> (T fitted, score, distinct) or None."""
        pts = self.seen()
        near = pts[np.hypot(pts[:, 0] - car[0], pts[:, 1] - car[1]) < self.check_reach] if len(pts) else pts
        if len(near) < 150:
            return None
        on_saved = compose1(T, car)
        cloud = mc.into_frame(car, near[:, 0], near[:, 1])
        local = self.walls[np.hypot(self.walls[:, 0] - on_saved[0], self.walls[:, 1] - on_saved[1]) < self.check_reach + win_xy + 2]
        if len(local) < 100:
            return None
        ref = mc.into_frame(on_saved, local[:, 0], local[:, 1])
        m = mc.match(ref, cloud, np.zeros(3), win_xy, win_deg, step, half=self.check_reach)
        if m is None:
            return None
        f = mc.match(ref, cloud, m[0], 0.3, 1.0, 0.2, res=0.05, half=self.check_reach)
        delta = f[0] if f is not None and f[1] >= 0.8 * m[1] else m[0]
        return compose1(compose1(on_saved, delta), inverse(car)), m[1], m[2]

    def keep_checking(self, car):
        """Once found: fit again in a small window; move the shift part way if clear. Never un-finds.
        3 misses in a row: a wide window (2 m, 12 deg), moved all the way if clear (localizer 2 has drifted).
        6 misses: a fresh look over the saved map as well; two that agree replace the shift (the old one is
        used meanwhile)."""
        if self.T is None:
            return False
        self.checks += 1
        wide = self.misses >= 3
        if self.misses >= 6 and self.misses % 2 == 0:
            T = self.look(car, replace=False)            # v72: the held shift stays in place (and on TF) meanwhile
            if T is not None:
                self.T, self.misses, self.found_by = T, 0, 're-look'
                self.relooks += 1
                self.last = 'found again by a fresh look'
                return True
        got = self.refine(car, self.T, 2.0 if wide else self.check[2], 12.0 if wide else self.check[3], step=1.0 if wide else 0.5)
        need = (self.accept[0], self.accept[1]) if wide else (self.check[0], self.check[1])
        if got is None or got[1] < need[0] or got[2] < need[1]:
            self.misses += 1
            self.last = 'check: no clear fit (%d in a row), the shift is kept' % self.misses + ('' if got is None else ' (%.0f %%)' % (100 * got[1]))
            return False
        self.misses = 0
        new = got[0]
        d = np.array([new[0] - self.T[0], new[1] - self.T[1], mc.wrap(new[2] - self.T[2])])
        self.T = self.T + (1.0 if wide else self.nudge) * d
        self.checks_ok += 1
        self.last = 'check: %.0f %% on the map, shift moved %.2f m, %.1f deg' % (100 * got[1], self.nudge * math.hypot(d[0], d[1]),
                                                                                 math.degrees(self.nudge * d[2]))
        return True

    def place(self, click_on_saved, car):
        """Someone clicked where the car is on the saved map. Refined by the LiDAR picture if it fits clearly."""
        T = compose1(click_on_saved, inverse(car))
        got = self.refine(car, T, 2.5, 25.0, step=1.5)
        refined = got is not None and got[1] >= self.accept[0] and got[2] >= self.accept[1]
        self.T, self.candidate, self.found_by = (got[0] if refined else T), None, 'click'
        return refined, (got[1] if got is not None else 0.0)


def main():
    import rclpy
    from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import LaserScan
    from std_msgs.msg import String
    from tf2_ros import Buffer, TransformBroadcaster, TransformListener
    import map_save

    def yaw_of(q):
        return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

    class MapAlign(Node):
        def __init__(self):
            super().__init__('map_align')
            p = lambda n, v: self.declare_parameter(n, v).value
            name = p('saved_map', '')
            folder = os.path.join(p('maps_dir', '/home/projects/maps'), name)
            d = map_save.load(folder)
            rows, cols = np.nonzero(d['lidar'] >= 65)
            res, origin = float(d['resolution']), d['origin']
            walls = np.column_stack([origin[0] + (cols + 0.5) * res, origin[1] + (rows + 0.5) * res])
            self.al = Aligner(walls)
            seed = os.environ.get('GODSPEED_SAVED_SHIFT')
            if seed:
                self.al.T = np.array([
                    float(v) for v in seed.split(',')
                ])
                self.al.found_by = 'restored shift'
            self.map_frame, self.saved_frame = p('map_frame', 'map'), p('saved_frame', 'saved')
            self.base_frame = p('base_frame', 'base_link')
            self.max_range = float(p('max_range', 12.0))
            self.every = float(p('look_every_s', 3.0))
            self.scan_n = 0
            self.lock = threading.Lock()
            self.worker = None
            self.tf = Buffer()
            self.listener = TransformListener(self.tf, self)
            self.broadcast = TransformBroadcaster(self)
            self.status_pub = self.create_publisher(String, p('status_topic', '/map_align/status'), 5)
            self.create_subscription(LaserScan, p('scan_topic', '/scan_filtered'), self.on_scan, qos_profile_sensor_data)
            self.create_subscription(PoseWithCovarianceStamped, '/initialpose', self.on_click, 2)
            self.create_timer(0.05, self.send_tf)
            self.create_timer(self.every, self.work)
            self.create_timer(1.0, self.status)
            self.get_logger().info('Finding where localizer 2\'s map lies on the saved map "%s" (%d wall cells): drive '
                                   '15 to 30 m by RC, or click where the car is (Publish 2D pose estimate, display '
                                   'frame %s).' % (name, len(walls), self.saved_frame))

        def pose_of(self, frame, stamp=None):
            try:
                t = self.tf.lookup_transform(self.map_frame, frame, stamp or Time()).transform
            except Exception:
                if stamp is None:
                    return None
                return self.pose_of(frame)                      # not at that moment: the newest will do
            return np.array([t.translation.x, t.translation.y, yaw_of(t.rotation)])

        def on_scan(self, msg):
            self.scan_n += 1
            if self.scan_n % 2:
                return                                          # every second scan is plenty
            at = self.pose_of(msg.header.frame_id, Time.from_msg(msg.header.stamp))
            if at is None:
                return
            r = np.asarray(msg.ranges, float)
            a = msg.angle_min + np.arange(len(r)) * msg.angle_increment + at[2]
            ok = np.isfinite(r) & (r > max(msg.range_min, 0.15)) & (r < self.max_range)
            with self.lock:
                self.al.add(np.column_stack([at[0] + r[ok] * np.cos(a[ok]), at[1] + r[ok] * np.sin(a[ok])]),
                            msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)

        def work(self):
            if self.worker is not None and self.worker.is_alive():
                return
            car = self.pose_of(self.base_frame)
            if car is None:
                self.al.last = 'no position from localizer 2 yet (TF %s -> %s)' % (self.map_frame, self.base_frame)
                return
            self.worker = threading.Thread(target=self.think, args=(car,), daemon=True)
            self.worker.start()

        def think(self, car):
            import copy

            with self.lock:
                original_T = self.al.T
                trial = copy.copy(self.al)
                trial.recent = list(self.al.recent)

            if trial.T is None:
                trial.look(car)
            else:
                trial.keep_checking(car)

            with self.lock:
                if self.al.T is not original_T:
                    return

                for key in (
                    'T', 'candidate', 'found_by',
                    'looks', 'checks', 'checks_ok',
                    'misses', 'relooks', 'last'
                ):
                    if hasattr(trial, key):
                        setattr(self.al, key, getattr(trial, key))

        def on_click(self, msg):
            if msg.header.frame_id not in (self.saved_frame, ''):
                self.get_logger().warn('Click ignored: given in frame "%s"; set the Foxglove 3D panel\'s display frame '
                                       'to %s.' % (msg.header.frame_id, self.saved_frame))
                return
            car = self.pose_of(self.base_frame)
            if car is None:
                self.get_logger().warn('Click ignored: no position from localizer 2 yet.')
                return
            q = msg.pose.pose
            with self.lock:
                refined, score = self.al.place(np.array([q.position.x, q.position.y, yaw_of(q.orientation)]), car)
            self.get_logger().info('PLACED by a click: %s' % ('refined by the LiDAR (%.0f %% on the map)' % (100 * score)
                                                              if refined else 'taken as clicked'))

        def send_tf(self):
            T = self.al.T
            if T is None:
                return
            t = TransformStamped()
            t.header.stamp = self.get_clock().now().to_msg()
            t.header.frame_id, t.child_frame_id = self.saved_frame, self.map_frame
            t.transform.translation.x, t.transform.translation.y = float(T[0]), float(T[1])
            t.transform.rotation.z, t.transform.rotation.w = math.sin(T[2] / 2), math.cos(T[2] / 2)
            self.broadcast.sendTransform(t)

        def status(self):
            al = self.al
            if al.T is not None:
                text = 'ON THE SAVED MAP (found by %s): checks %d of %d fitted; %s' % (al.found_by, al.checks_ok, al.checks, al.last)
            else:
                text = 'FINDING THE SAVED MAP: %d looks; %s. Drive on, or click where the car is.' % (al.looks, al.last)
            self.status_pub.publish(String(data=text))

    rclpy.init()
    node = MapAlign()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
