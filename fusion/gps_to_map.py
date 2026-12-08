#!/usr/bin/env python3
"""
gps_to_map.py - bring GPS into the map filter by itself, when and only when it is usable.

    /fix (GPS) ------------+
    /odometry/local -------+--> this node --> /gps/map_pose     position on the map, for ekf_map
    /odometry/map ---------+              --> /gps/map_heading  GPS course as a heading on the map
    /gps/heading ----------+              --> /gps/map_status   one line saying what it is doing

Started by localizer2.launch.py when the GPS receiver is plugged in. Nothing has to be set:

  NO FIX      the receiver has no position (indoors). Nothing is passed on.
  POOR        it has one, but its fix-to-fix steps do not match how far the wheels and
              gyroscope say the car moved (jumps indoors and near walls, or a position
              that stands still while the car drives). Nothing is passed on.
  LINING UP   the fix is good. The map made by SLAM starts wherever the car started and
              faces whichever way it faced; GPS works in east/north. Before GPS can be
              used the two have to be laid over each other, which takes a stretch of
              driving: at least align_min_pairs fixes and enough distance that the turn
              between the two is known to align_use_std_deg. Nothing is passed on yet.
  IN USE      every good fix is passed to the map filter as a position on the map.

The tests for POOR compare GPS only with the car's own motion, never with where the map
filter thinks the car is. So a filter that has drifted cannot make good GPS look bad (that
was the 37 m problem on 2 Dec). There are two (the second since v37, after 3 Dec):
  steps   each fix-to-fix step against how far the wheels and gyro say the car moved
  shape   the last ~20 fixes laid over the path the local filter (wheels + gyro) drove in
          the same seconds. Wheels + gyro are good to centimetres over 20 s, so what does
          not fit is GPS error: wandering near buildings, lagging, smoothing at low speed.

How uncertain a passed-on position is: gps_xy_std or that measured shape miss, whichever is
larger, plus what the remaining doubt about the turn between map and east/north is worth at
that distance from where they were lined up. The doubt about the turn is worked out from the
miss actually measured, not from an assumed 1 m.

Fixes are not passed on while the car stands still (the wheels already say it is not moving,
and a standing GPS only wanders). If GPS follows the car's path but stays far from the map
for align_redo_after fixes in a row, the line-up is done again from scratch.

The GPS antenna is not at the rear axle and each fix is about gps_delay_s old; both are
corrected with the map filter's own heading and speed.
"""
import math
from collections import deque

EARTH_A = 6378137.0
EARTH_E2 = 6.69437999014e-3


def enu_factors(lat0_deg):
    """Metres per degree east and north at this latitude."""
    lat = math.radians(lat0_deg)
    s = math.sin(lat)
    w = math.sqrt(1.0 - EARTH_E2 * s * s)
    east = math.radians(1.0) * EARTH_A / w * math.cos(lat)
    north = math.radians(1.0) * EARTH_A * (1.0 - EARTH_E2) / w ** 3
    return east, north


def rotate(x, y, a):
    c, s = math.cos(a), math.sin(a)
    return c * x - s * y, s * x + c * y


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def fit_turn_and_shift(pairs):
    """Least-squares turn + shift that lays GPS points (east, north) onto map points.

    pairs = [(ge, gn, mx, my), ...]. Returns (turn, shift_x, shift_y, typical miss in m,
    sum of squared distances of the GPS points from their middle, middle of the map points).
    """
    n = len(pairs)
    gcx = sum(p[0] for p in pairs) / n
    gcy = sum(p[1] for p in pairs) / n
    mcx = sum(p[2] for p in pairs) / n
    mcy = sum(p[3] for p in pairs) / n
    dot = cross = spread = 0.0
    for ge, gn, mx, my in pairs:
        gx, gy, ax, ay = ge - gcx, gn - gcy, mx - mcx, my - mcy
        dot += gx * ax + gy * ay
        cross += gx * ay - gy * ax
        spread += gx * gx + gy * gy
    turn = math.atan2(cross, dot)
    rx, ry = rotate(gcx, gcy, turn)
    sx, sy = mcx - rx, mcy - ry
    miss = 0.0
    for ge, gn, mx, my in pairs:
        px, py = rotate(ge, gn, turn)
        miss += (px + sx - mx) ** 2 + (py + sy - my) ** 2
    return turn, sx, sy, math.sqrt(miss / n), spread, (mcx, mcy)


class GpsToMap:
    """All the decisions, with no ROS in it."""

    def __init__(self, gps_xy_std=1.0, antenna=(0.186, 0.050), gps_delay_s=0.3,
                 step_tolerance=1.0, step_history=8, step_min=5,
                 align_min_pairs=12, align_use_std_deg=3.0, align_freeze_std_deg=1.0,
                 align_max_miss=2.0, pair_spacing=0.5, max_pairs=400, fix_timeout=3.0,
                 shape_fixes=20, shape_window_s=30.0, shape_min_fixes=8, shape_min_radius=2.0,
                 shape_max_miss=1.5, shape_max_turn_deg=6.0, min_speed=0.2, align_redo_after=30,
                 legacy=False):
        self.gps_xy_std = gps_xy_std
        self.antenna = antenna
        self.delay = gps_delay_s
        self.step_tolerance = step_tolerance
        self.step_min = step_min
        self.steps = deque(maxlen=step_history)
        self.align_min_pairs = align_min_pairs
        self.align_use_std = math.radians(align_use_std_deg)
        self.align_freeze_std = math.radians(align_freeze_std_deg)
        self.align_max_miss = align_max_miss
        self.pair_spacing = pair_spacing
        self.max_pairs = max_pairs
        self.fix_timeout = fix_timeout
        self.shape_window_s = shape_window_s
        self.shape_min_fixes = shape_min_fixes
        self.shape_min_radius = shape_min_radius
        self.shape_max_miss = shape_max_miss
        self.shape_max_turn = math.radians(shape_max_turn_deg)
        self.local_turn = None        # turn between east/north and the local filter's frame, learned as we go
        self.turned = 0               # fixes in a row whose path was turned against that
        self.min_speed = min_speed
        self.align_redo_after = align_redo_after
        self.legacy = legacy          # True = decide as v36 did (for comparing on a recording)
        self.recent = deque(maxlen=shape_fixes)    # (t, east, north, local x, local y)
        self.shape_miss = None        # m: how far GPS is from the car's own path over the last fixes
        self.shape_len = 0.0          # m: how much path that was judged on
        self.map_gap = deque(maxlen=20)            # m: GPS on the map against the map filter's path
        self.apart = 0                # fixes in a row with GPS far from the map
        self.origin = None            # (lat0, lon0, metres per degree east, north)
        self.last = None              # (t, east, north, local x, local y)
        self.pairs = []
        self.fit = None               # (turn, sx, sy, miss, turn_std, middle)
        self.frozen = False
        self.state = 'NO FIX'
        self.reason = 'no position from the receiver yet'

    # --- helpers ---
    def to_enu(self, lat, lon):
        if self.origin is None:
            east, north = enu_factors(lat)
            self.origin = (lat, lon, east, north)
        lat0, lon0, east, north = self.origin
        return (lon - lon0) * east, (lat - lat0) * north

    def steps_ok(self):
        if len(self.steps) < self.step_min:
            return False, 'checking the fix against the car\'s own motion'
        errs = sorted(e for e, _ in self.steps)
        median = errs[len(errs) // 2]
        stuck = sum(1 for _, s in self.steps if s)
        if stuck > 1:
            return False, 'the GPS position stands still while the car moves'
        if median > self.step_tolerance:
            return False, f'GPS steps differ from the car\'s motion by {median:.1f} m'
        return True, ''

    def shape(self, t):
        """Lay the recent fixes over the local filter's path of the same seconds.
        -> (typical miss in m, path length judged on, turn, how well the turn is known)
           or (None, 0, 0, 0) when the car has not moved enough to judge."""
        pts = [p for p in self.recent if t - p[0] <= self.shape_window_s]
        if len(pts) < self.shape_min_fixes:
            return None, 0.0, 0.0, 0.0
        n = len(pts)
        cx, cy = sum(p[3] for p in pts) / n, sum(p[4] for p in pts) / n
        if math.sqrt(sum((p[3] - cx) ** 2 + (p[4] - cy) ** 2 for p in pts) / n) < self.shape_min_radius:
            return None, 0.0, 0.0, 0.0
        turn, _, _, miss, spread, _ = fit_turn_and_shift([(p[1], p[2], p[3], p[4]) for p in pts])
        length = sum(math.hypot(b[3] - a[3], b[4] - a[4]) for a, b in zip(pts, pts[1:]))
        return miss, length, turn, max(self.gps_xy_std, miss) / math.sqrt(spread) if spread > 0 else math.inf

    def shape_ok(self, t):
        """The shape test. -> (ok, reason). Updates shape_miss when it could judge."""
        miss, length, turn, turn_std = self.shape(t)
        if miss is None:
            return True, ''
        self.shape_miss, self.shape_len = miss, length
        if miss > self.shape_max_miss:
            return False, f'GPS does not follow the path the car drove ({miss:.1f} m off over the last {length:.0f} m)'
        # A GPS that slides steadily sideways still fits the path, but turned. The turn between
        # east/north and the local filter's frame only changes as slowly as the gyro drifts.
        if self.local_turn is None:
            if turn_std < math.radians(3.0):
                self.local_turn = turn
            return True, ''
        off = wrap(turn - self.local_turn)
        if abs(off) > max(self.shape_max_turn, 3.0 * turn_std):
            self.turned += 1
            if self.turned > 2 * self.recent.maxlen:           # it has stayed turned: the old value was the wrong one
                self.local_turn, self.turned = turn, 0
                return True, ''
            return False, (f'GPS is sliding: its path is turned {math.degrees(abs(off)):.0f} deg against '
                           f'the path the car drove')
        self.turned = 0
        self.local_turn = wrap(self.local_turn + 0.1 * off)
        return True, ''

    def typical_gap(self):
        g = sorted(self.map_gap)
        return g[len(g) // 2] if len(g) >= 5 else None

    def usable_fit(self):
        return (self.fit is not None and self.fit[4] <= self.align_use_std
                and self.fit[3] <= self.align_max_miss)

    def no_fix(self, why='the receiver reports no position'):
        self.steps.clear()
        self.recent.clear()
        self.shape_miss = None
        self.last = None
        self.state, self.reason = 'NO FIX', why

    # --- one GPS fix ---
    def on_fix(self, t, lat, lon, has_fix, local_xy, map_pose):
        """local_xy = (x, y) from the local filter now, or None.
        map_pose = (x, y, yaw, forward speed) from the map filter now, or None.
        Returns None, or (x, y, std) = the rear axle's position on the map and how sure."""
        if not has_fix or lat != lat or lon != lon:
            self.no_fix()
            return None
        if local_xy is None:
            self.state, self.reason = 'POOR', 'waiting for the local filter'
            return None
        e, n = self.to_enu(lat, lon)
        car_step = 0.0
        if self.last is not None and 0.0 < t - self.last[0] <= self.fix_timeout:
            gps_step = math.hypot(e - self.last[1], n - self.last[2])
            car_step = math.hypot(local_xy[0] - self.last[3], local_xy[1] - self.last[4])
            self.steps.append((abs(gps_step - car_step), gps_step < 0.03 and car_step > 0.3))
        elif self.last is not None:
            self.steps.clear()                    # a gap: start the checks again
            self.recent.clear()
        self.last = (t, e, n, local_xy[0], local_xy[1])
        self.recent.append(self.last)

        ok, why = self.steps_ok()
        if not ok:
            self.state, self.reason = 'POOR', why
            return None
        if not self.legacy:
            ok, why = self.shape_ok(t)
            if not ok:
                self.state, self.reason = 'POOR', why
                return None
        if map_pose is None:
            self.state, self.reason = 'LINING UP', 'waiting for the map filter'
            return None
        x, y, yaw, speed = map_pose
        noise = self.gps_xy_std if self.legacy else max(self.gps_xy_std, self.shape_miss or 0.0)
        ax, ay = rotate(self.antenna[0], self.antenna[1], yaw)       # rear axle -> antenna, on the map
        bx, by = rotate(speed * self.delay, 0.0, yaw)                # distance driven since the fix was taken
        ant_then = (x + ax - bx, y + ay - by)                        # where the antenna was when the fix was taken

        if not self.frozen:
            if not self.pairs or math.hypot(ant_then[0] - self.pairs[-1][2],
                                            ant_then[1] - self.pairs[-1][3]) >= self.pair_spacing:
                self.pairs.append((e, n, ant_then[0], ant_then[1]))
                if len(self.pairs) > self.max_pairs:
                    self.pairs.pop(0)
                if len(self.pairs) >= self.align_min_pairs:
                    turn, sx, sy, miss, spread, middle = fit_turn_and_shift(self.pairs)
                    doubt = self.gps_xy_std if self.legacy else max(noise, miss)
                    turn_std = doubt / math.sqrt(spread) if spread > 0 else math.inf
                    self.fit = (turn, sx, sy, miss, turn_std, middle)
                    if turn_std <= self.align_freeze_std and miss <= self.align_max_miss:
                        self.frozen = True

        if not self.usable_fit():
            if self.fit is None:
                self.reason = f'{len(self.pairs)} of {self.align_min_pairs} fixes collected while moving'
            elif self.fit[3] > self.align_max_miss:
                self.reason = f'GPS and map do not fit yet (typical miss {self.fit[3]:.1f} m)'
            else:
                self.reason = (f'turn between map and east/north known to {math.degrees(self.fit[4]):.1f} deg, '
                               f'need {math.degrees(self.align_use_std):.0f}: keep driving')
            self.state = 'LINING UP'
            return None

        turn, sx, sy, miss, turn_std, middle = self.fit
        px, py = rotate(e, n, turn)
        px, py = px + sx, py + sy                                    # antenna on the map, when the fix was taken
        far = math.hypot(px - middle[0], py - middle[1])
        if not self.legacy:
            noise = max(noise, miss)                                 # never claim better than the line-up fitted
        std = math.sqrt(noise ** 2 + (turn_std * far) ** 2)
        self.state = 'IN USE'
        self.reason = (f'turn {math.degrees(turn):+.1f} deg known to {math.degrees(turn_std):.1f} deg'
                       + (', settled' if self.frozen else ', still refining'))
        if self.legacy:
            return px - ax + bx, py - ay + by, std

        # how far GPS and the map filter are apart (for the status line, and to redo a line-up
        # that has stopped fitting; never a reason to call the GPS itself poor)
        self.map_gap.append(math.hypot(px - ant_then[0], py - ant_then[1]))
        gap = self.typical_gap()
        if gap is not None:
            self.reason += f'; GPS and map {gap:.1f} m apart'
            self.apart = self.apart + 1 if gap > 2.0 * self.align_max_miss else 0
            if self.apart >= self.align_redo_after:
                self.pairs, self.fit, self.frozen, self.apart = [], None, False, 0
                self.map_gap.clear()
                self.state = 'LINING UP'
                self.reason = f'GPS and map came {gap:.1f} m apart: lining up again'
                return None
        if abs(speed) < self.min_speed and car_step < 0.5 * self.min_speed:
            self.reason += '; car standing, fix not passed on'
            return None
        return px - ax + bx, py - ay + by, std

    # --- GPS course (a heading in east/north) ---
    def on_heading(self, yaw_enu, std):
        """Returns None, or (heading on the map, std)."""
        if self.state != 'IN USE' or not self.usable_fit():
            return None
        return wrap(yaw_enu + self.fit[0]), math.sqrt(std ** 2 + self.fit[4] ** 2)

    def check_timeout(self, t):
        if self.last is not None and t - self.last[0] > self.fix_timeout and self.state != 'NO FIX':
            self.no_fix('no GPS position for %.0f s' % self.fix_timeout)


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def main():
    import rclpy
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from sensor_msgs.msg import Imu, NavSatFix
    from std_msgs.msg import String

    BIG = 1e6

    class GpsToMapNode(Node):
        def __init__(self):
            super().__init__('gps_to_map')
            p = self.declare_parameter
            self.logic = GpsToMap(
                gps_xy_std=float(p('gps_xy_std', 1.0).value),
                antenna=(float(p('antenna_x', 0.186).value), float(p('antenna_y', 0.050).value)),
                gps_delay_s=float(p('gps_delay_s', 0.3).value),
                step_tolerance=float(p('step_tolerance', 1.0).value),
                align_min_pairs=int(p('align_min_pairs', 12).value),
                align_use_std_deg=float(p('align_use_std_deg', 3.0).value),
                align_freeze_std_deg=float(p('align_freeze_std_deg', 1.0).value),
                align_max_miss=float(p('align_max_miss', 2.0).value),
                shape_max_miss=float(p('shape_max_miss', 1.5).value),
                shape_max_turn_deg=float(p('shape_max_turn_deg', 6.0).value),
                min_speed=float(p('min_speed', 0.2).value),
                align_redo_after=int(p('align_redo_after', 30).value))
            self.map_frame = p('map_frame', 'map').value
            self.local = None
            self.map_pose = None
            self.said = None
            self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, p('pose_out', '/gps/map_pose').value, 10)
            self.heading_pub = self.create_publisher(Imu, p('heading_out', '/gps/map_heading').value, 10)
            self.status_pub = self.create_publisher(String, p('status_out', '/gps/map_status').value, 5)
            self.create_subscription(NavSatFix, p('fix_in', '/fix').value, self.on_fix, 10)
            self.create_subscription(Odometry, p('local_in', '/odometry/local').value, self.on_local, 20)
            self.create_subscription(Odometry, p('map_in', '/odometry/map').value, self.on_map, 20)
            self.create_subscription(Imu, p('heading_in', '/gps/heading').value, self.on_heading, 10)
            self.create_timer(1.0, self.tick)
            self.get_logger().info('GPS will join the map filter by itself once its fix is good and it has been '
                                   'lined up with the map (a stretch of driving).')

        def now(self):
            return self.get_clock().now().nanoseconds * 1e-9

        def on_local(self, m):
            self.local = (m.pose.pose.position.x, m.pose.pose.position.y)

        def on_map(self, m):
            self.map_pose = (m.pose.pose.position.x, m.pose.pose.position.y,
                             yaw_of(m.pose.pose.orientation), m.twist.twist.linear.x)

        def on_fix(self, m):
            out = self.logic.on_fix(self.now(), m.latitude, m.longitude, m.status.status >= 0,
                                    self.local, self.map_pose)
            self.say()
            if out is None:
                return
            x, y, std = out
            msg = PoseWithCovarianceStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self.map_frame
            msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
            msg.pose.pose.orientation.w = 1.0
            cov = [0.0] * 36
            cov[0] = cov[7] = std ** 2
            cov[14] = cov[21] = cov[28] = cov[35] = BIG
            msg.pose.covariance = cov
            self.pose_pub.publish(msg)

        def on_heading(self, m):
            out = self.logic.on_heading(yaw_of(m.orientation), math.sqrt(max(m.orientation_covariance[8], 0.0)))
            if out is None:
                return
            yaw, std = out
            msg = Imu()
            msg.header.stamp = m.header.stamp
            msg.header.frame_id = m.header.frame_id
            msg.orientation.z, msg.orientation.w = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
            msg.orientation_covariance = [BIG, 0.0, 0.0, 0.0, BIG, 0.0, 0.0, 0.0, std ** 2]
            msg.angular_velocity_covariance[0] = -1.0
            msg.linear_acceleration_covariance[0] = -1.0
            self.heading_pub.publish(msg)

        def tick(self):
            self.logic.check_timeout(self.now())
            self.say()
            self.status_pub.publish(String(data=f'GPS {self.logic.state}: {self.logic.reason}'))

        def say(self):
            if self.logic.state != self.said:
                self.said = self.logic.state
                self.get_logger().info(f'GPS {self.logic.state}: {self.logic.reason}')

    rclpy.init()
    node = GpsToMapNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
