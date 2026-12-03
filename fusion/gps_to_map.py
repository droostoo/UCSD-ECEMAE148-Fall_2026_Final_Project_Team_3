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

The test for POOR compares GPS only with the car's own motion over the last few seconds,
never with where the filter thinks the car is. So a filter that has drifted cannot make
good GPS look bad (that was the 37 m problem on 2 Dec).

How uncertain a passed-on position is: gps_xy_std, plus what the remaining doubt about
the turn between map and east/north is worth at that distance from where they were lined up.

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
                 align_max_miss=2.0, pair_spacing=0.5, max_pairs=400, fix_timeout=3.0):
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

    def usable_fit(self):
        return (self.fit is not None and self.fit[4] <= self.align_use_std
                and self.fit[3] <= self.align_max_miss)

    def no_fix(self, why='the receiver reports no position'):
        self.steps.clear()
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
        if self.last is not None and 0.0 < t - self.last[0] <= self.fix_timeout:
            gps_step = math.hypot(e - self.last[1], n - self.last[2])
            car_step = math.hypot(local_xy[0] - self.last[3], local_xy[1] - self.last[4])
            self.steps.append((abs(gps_step - car_step), gps_step < 0.03 and car_step > 0.3))
        elif self.last is not None:
            self.steps.clear()                    # a gap: start the check again
        self.last = (t, e, n, local_xy[0], local_xy[1])

        ok, why = self.steps_ok()
        if not ok:
            self.state, self.reason = 'POOR', why
            return None
        if map_pose is None:
            self.state, self.reason = 'LINING UP', 'waiting for the map filter'
            return None
        x, y, yaw, speed = map_pose
        ax, ay = rotate(self.antenna[0], self.antenna[1], yaw)       # rear axle -> antenna, on the map
        bx, by = rotate(speed * self.delay, 0.0, yaw)                # distance driven since the fix was taken

        if not self.frozen:
            ant_then = (x + ax - bx, y + ay - by)                    # where the antenna was when the fix was taken
            if not self.pairs or math.hypot(ant_then[0] - self.pairs[-1][2],
                                            ant_then[1] - self.pairs[-1][3]) >= self.pair_spacing:
                self.pairs.append((e, n, ant_then[0], ant_then[1]))
                if len(self.pairs) > self.max_pairs:
                    self.pairs.pop(0)
                if len(self.pairs) >= self.align_min_pairs:
                    turn, sx, sy, miss, spread, middle = fit_turn_and_shift(self.pairs)
                    turn_std = self.gps_xy_std / math.sqrt(spread) if spread > 0 else math.inf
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
        std = math.sqrt(self.gps_xy_std ** 2 + (turn_std * far) ** 2)
        self.state = 'IN USE'
        self.reason = (f'turn {math.degrees(turn):+.1f} deg known to {math.degrees(turn_std):.1f} deg'
                       + (', settled' if self.frozen else ', still refining'))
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
                align_max_miss=float(p('align_max_miss', 2.0).value))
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
