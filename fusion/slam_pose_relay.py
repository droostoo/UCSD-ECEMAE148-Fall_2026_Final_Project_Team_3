#!/usr/bin/env python3
"""
slam_pose_relay.py - give slam_toolbox's position a known uncertainty.

slam_toolbox publishes where it thinks the car is on /pose, with its own
uncertainty numbers. A Kalman filter weighs every input by its uncertainty, so
those numbers decide how hard each SLAM fix pulls the estimate. This republishes
/pose on /slam/pose with fixed, stated values (xy_std, yaw_std_deg) so the
filter's behaviour is predictable and can be tuned.

SLAM can only place the car when the LiDAR sees something. In the open (nothing within
12 m) slam_toolbox just repeats the wheels' and gyroscope's own estimate, and it must not
be trusted to 5 cm then, or GPS could never correct it. So this node also watches
/scan_filtered: when the last scan had fewer than min_points readings, or they covered
fewer than min_sectors of the twelve 30-degree directions around the car, the position is
passed on with open_xy_std / open_yaw_std_deg instead (large: it then hardly counts).

When the LiDAR sees enough again (the car drives up to a building after open ground), the
position is not trusted to xy_std at once: its uncertainty comes down from the open value
over settle_s seconds. Whatever gap built up between SLAM and the GPS-led position in the
open is then closed over a few seconds instead of in one jump (since v37).

Used by localizer2.launch.py (the map filter on the car) and replay.launch.py setup:=slam_ekf.
"""
import math

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

BIG = 1e6  # "don't use this value" variance


def scan_support(ranges, angle_min, angle_increment, range_min, range_max):
    """How much a scan gives SLAM to hold on to: (valid readings, 30-degree sectors with at least 3)."""
    sectors = [0] * 12
    count = 0
    for i, r in enumerate(ranges):
        if r != r or r in (float('inf'), float('-inf')) or not range_min <= r <= range_max:
            continue
        count += 1
        a = (angle_min + i * angle_increment) % (2.0 * math.pi)
        sectors[min(11, int(a / (math.pi / 6.0)))] += 1
    return count, sum(1 for n in sectors if n >= 3)


def enough_to_match(points, sectors, min_points, min_sectors):
    return points >= min_points and sectors >= min_sectors


def eased(trusted, open_, since_back, settle_s):
    """Uncertainty `since_back` seconds after the LiDAR saw enough again: from the open value
    down to the trusted one over settle_s, in equal ratios (3 m, 1.1 m, 0.4 m, 0.14 m, 0.05 m)."""
    if settle_s <= 0 or since_back >= settle_s:
        return trusted
    return trusted * (open_ / trusted) ** (1.0 - max(since_back, 0.0) / settle_s)


def motion_agrees(slam_then, slam_now, odom_then, odom_now, max_step=0.3, max_turn_deg=2.0):
    """Did SLAM's position change the way wheels + gyro say the car moved? Each argument is (x, y, heading).
    Over a few seconds the gyro's heading is good to a fraction of a degree, so a SLAM heading that changed
    differently is SLAM's mistake (or a loop being closed), not the car's motion."""
    wrap = lambda a: (a + math.pi) % (2.0 * math.pi) - math.pi
    turn = abs(math.degrees(wrap((slam_now[2] - slam_then[2]) - (odom_now[2] - odom_then[2]))))
    step = abs(math.hypot(slam_now[0] - slam_then[0], slam_now[1] - slam_then[1])
               - math.hypot(odom_now[0] - odom_then[0], odom_now[1] - odom_then[1]))
    return turn <= max_turn_deg and step <= max_step


class MotionCheck:
    """Keeps the last few seconds of SLAM positions and wheels + gyro positions, and says whether the newest
    SLAM position agrees with the car's own motion: against the SLAM position before it, and against the one
    `window_s` ago (a slow wander adds up there)."""

    def __init__(self, max_step=0.3, max_turn_deg=2.0, window_s=5.0, window_turn_deg=1.5):
        self.max_step, self.max_turn, self.window_s, self.window_turn = max_step, max_turn_deg, window_s, window_turn_deg
        self.odom, self.slam = [], []                    # (t, x, y, heading)

    def add_odom(self, t, x, y, yaw):
        self.odom.append((t, x, y, yaw))
        while len(self.odom) > 2 and t - self.odom[0][0] > self.window_s + 5.0:
            self.odom.pop(0)

    def odom_at(self, t):
        o = self.odom
        if not o or t < o[0][0] - 0.5 or t > o[-1][0] + 0.5:
            return None
        for a, b in zip(o, o[1:]):
            if a[0] <= t <= b[0]:
                f = (t - a[0]) / max(b[0] - a[0], 1e-9)
                wrap = (b[3] - a[3] + math.pi) % (2.0 * math.pi) - math.pi
                return (a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]), a[3] + f * wrap)
        return o[0][1:] if t < o[0][0] else o[-1][1:]

    def agrees(self, t, x, y, yaw):
        """-> True / False, or None when it cannot be judged (no wheels + gyro position for that time yet)."""
        now = self.odom_at(t)
        self.slam.append((t, x, y, yaw, now))
        while len(self.slam) > 2 and t - self.slam[0][0] > self.window_s + 2.0:
            self.slam.pop(0)
        if now is None or len(self.slam) < 2:
            return None
        ok = True
        prev = self.slam[-2]
        if prev[4] is not None:
            ok = motion_agrees(prev[1:4], (x, y, yaw), prev[4], now, self.max_step, self.max_turn)
        old = next((s for s in self.slam if t - s[0] <= self.window_s and s[4] is not None), None)
        if ok and old is not None and old is not self.slam[-1]:
            ok = motion_agrees(old[1:4], (x, y, yaw), old[4], now, 1e9, self.window_turn)
        return ok


def fixed_covariance(xy_std, yaw_std_rad):
    """6x6 row-major covariance: x, y, z, roll, pitch, yaw."""
    c = [0.0] * 36
    c[0] = c[7] = xy_std ** 2
    c[14] = c[21] = c[28] = BIG
    c[35] = yaw_std_rad ** 2
    return c


class SlamPoseRelay(Node):
    def __init__(self):
        super().__init__('slam_pose_relay')
        p = self.declare_parameter
        pose_in = p('pose_in', '/pose').value
        pose_out = p('pose_out', '/slam/pose').value
        self.xy_std = float(p('xy_std', 0.05).value)
        self.yaw_std = math.radians(float(p('yaw_std_deg', 2.0).value))
        self.open_xy_std = float(p('open_xy_std', 3.0).value)
        self.open_yaw_std = math.radians(float(p('open_yaw_std_deg', 30.0).value))
        self.settle_s = float(p('settle_s', 3.0).value)
        self.back_at = None            # when the LiDAR saw enough again after open ground
        self.cov = fixed_covariance(self.xy_std, self.yaw_std)
        self.open_cov = fixed_covariance(self.open_xy_std, self.open_yaw_std)
        self.min_points = int(p('min_points', 60).value)
        self.min_sectors = int(p('min_sectors', 4).value)
        self.max_range = float(p('max_range', 12.0).value)
        self.supported = True          # until a scan says otherwise
        # v49, off unless asked for (lidar_input:=both): SLAM is also held back while its position changes
        # differently from what wheels + gyro say the car did (its heading wandered on open ground, 7 Dec).
        self.check = None
        self.agreed = True
        self.held = 0
        if bool(p('motion_check', False).value):
            from nav_msgs.msg import Odometry
            self.check = MotionCheck(float(p('motion_max_step', 0.3).value), float(p('motion_max_turn_deg', 2.0).value),
                                     float(p('motion_window_s', 5.0).value), float(p('motion_window_turn_deg', 1.5).value))
            self.create_subscription(Odometry, p('local_in', '/odometry/local').value, self.on_local, 50)
        self.pub = self.create_publisher(PoseWithCovarianceStamped, pose_out, 10)
        self.create_subscription(PoseWithCovarianceStamped, pose_in, self.on_pose, 10)
        self.create_subscription(LaserScan, p('scan_in', '/scan_filtered').value, self.on_scan,
                                 qos_profile_sensor_data)
        self.count = 0
        self.get_logger().info(f'{pose_in} -> {pose_out} with fixed uncertainty '
                               f'(large while the LiDAR sees too little to match)')

    def on_scan(self, msg):
        points, sectors = scan_support(msg.ranges, msg.angle_min, msg.angle_increment,
                                       max(msg.range_min, 0.03), min(msg.range_max, self.max_range))
        ok = enough_to_match(points, sectors, self.min_points, self.min_sectors)
        if ok != self.supported:
            self.supported = ok
            self.back_at = self.get_clock().now().nanoseconds * 1e-9 if ok else None
            self.get_logger().info(
                'LiDAR sees enough again: SLAM position trusted.' if ok else
                f'LiDAR sees too little ({points} readings in {sectors} of 12 directions): '
                'SLAM position hardly counts until it sees more.')

    def on_local(self, msg):
        q, s = msg.pose.pose.orientation, msg.header.stamp
        self.check.add_odom(s.sec + s.nanosec * 1e-9, msg.pose.pose.position.x, msg.pose.pose.position.y,
                            math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)))

    def on_pose(self, msg):
        trusted = self.supported
        if self.check is not None:
            q, s, pos = msg.pose.pose.orientation, msg.header.stamp, msg.pose.pose.position
            ok = self.check.agrees(s.sec + s.nanosec * 1e-9, pos.x, pos.y,
                                   math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)))
            if ok is False:
                self.held += 1
                if self.agreed:
                    self.get_logger().info('SLAM moved differently from wheels + gyro: its position hardly counts '
                                           'until they agree again.')
            elif ok and not self.agreed and self.supported:
                self.back_at = self.get_clock().now().nanoseconds * 1e-9      # ease back in, as after open ground
            if ok is not None:
                self.agreed = ok
            trusted = trusted and self.agreed
        msg.pose.covariance = self.cov if trusted else self.open_cov
        if trusted and self.back_at is not None:
            since = self.get_clock().now().nanoseconds * 1e-9 - self.back_at
            if since < self.settle_s:
                msg.pose.covariance = fixed_covariance(
                    eased(self.xy_std, self.open_xy_std, since, self.settle_s),
                    eased(self.yaw_std, self.open_yaw_std, since, self.settle_s))
            else:
                self.back_at = None
        self.pub.publish(msg)
        self.count += 1
        if self.count == 1:
            self.get_logger().info(f'First SLAM position relayed (frame {msg.header.frame_id}).')


def main():
    rclpy.init()
    node = SlamPoseRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
