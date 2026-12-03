#!/usr/bin/env python3
"""
scan_filter.py - remove the car's own body from the LiDAR scan.

The LD06 sees parts of the car behind it. Mapping would draw those as walls
that follow the car around. This republishes /scan as /scan_filtered with:
  - every reading inside a blocked arc set to "no return" (inf)
  - readings closer than min_range (default 3 cm: the LD06's own limit) set to inf
Everything else is kept, so close obstacles in front and to the sides still show.

Angles are ROS-standard and measured from the LiDAR: 0 = straight ahead,
+90 = left, -90 = right, 180 = straight back.

Optional floor filter (floor_filter:=true, off by default):
The LiDAR sits a little nose-down, so ahead of the car its beam slowly drops and
eventually hits the floor. A 2D mapper takes those floor hits for a wall that moves
with the car. With the tilt known, each reading's height above the floor is
    height = lidar_height - range * cos(angle) * sin(pitch)      (plus a roll term)
and readings that could be the floor are removed. The tilt isn't exact (soft
suspension), so "could be" means: anywhere in pitch +/- pitch_tolerance_deg the
reading would be within floor_clearance of the floor. In practice this drops
readings far AHEAD and keeps the sides and rear at full range.

Run (normally from godspeed.launch.py, which reads config/fusion.yaml):
    python3 scan_filter.py --ros-args -r __node:=scan_filter --params-file config/fusion.yaml
blocked_arcs_deg is a flat list of start,end pairs in degrees, counter-clockwise:
[158, 191] blocks the camera post and GPS antenna behind the LiDAR.
"""
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan


def parse_arcs(flat):
    """[a1, b1, a2, b2, ...] in degrees -> [(a1, b1), ...] normalised to 0..360."""
    flat = list(flat)
    if len(flat) % 2:
        raise ValueError('blocked_arcs_deg needs pairs: [start, end, start, end, ...]')
    return [(flat[i] % 360.0, flat[i + 1] % 360.0) for i in range(0, len(flat), 2)]


def in_arc(deg, arc):
    """Is angle deg (any value) inside arc (start, end), going counter-clockwise?"""
    d = deg % 360.0
    a, b = arc
    return a <= d <= b if a <= b else (d >= a or d <= b)


def blocked_mask(angle_min, angle_increment, n, arcs):
    """True for each beam index that falls in a blocked arc."""
    return [any(in_arc(math.degrees(angle_min + i * angle_increment), arc) for arc in arcs)
            for i in range(n)]


def filter_ranges(ranges, mask, min_range, max_range):
    """Blocked beams, readings too close or too far, zeros and NaNs become inf."""
    out = []
    for r, blocked in zip(ranges, mask):
        if blocked or not math.isfinite(r) or r < min_range or r > max_range:
            out.append(math.inf)
        else:
            out.append(r)
    return out


def floor_limit(height, pitch_deg, tol_deg, clearance):
    """Forward distance (m) beyond which a reading may be the floor, or inf."""
    worst = math.radians(pitch_deg + tol_deg)
    return (height - clearance) / math.sin(worst) if worst > 0 else math.inf


def floor_mask(angle_min, angle_increment, ranges, height, pitch_deg, roll_deg,
               tol_deg, clearance):
    """True for each reading that could be a floor hit.

    pitch_deg + = nose down, roll_deg + = right side lower (same as SENSOR_MOUNTS).
    The lowest height the reading could have, over pitch +/- tol and roll +/- tol,
    is compared with floor_clearance."""
    pitches = (math.radians(pitch_deg - tol_deg), math.radians(pitch_deg + tol_deg))
    rolls = (math.radians(roll_deg - tol_deg), math.radians(roll_deg + tol_deg)) \
        if roll_deg else (0.0,)
    out = []
    for i, r in enumerate(ranges):
        if not math.isfinite(r):
            out.append(False)
            continue
        a = angle_min + i * angle_increment
        c, s_ = math.cos(a), math.sin(a)
        lowest = min(height + r * (-c * math.sin(p) + s_ * math.sin(q) * math.cos(p))
                     for p in pitches for q in rolls)
        out.append(lowest <= clearance)
    return out


class ScanFilter(Node):
    def __init__(self):
        super().__init__('scan_filter')
        p = self.declare_parameter
        self.min_range = float(p('min_range', 0.03).value)
        self.max_range = float(p('max_range', 12.0).value)
        self.arcs = parse_arcs(p('blocked_arcs_deg', [158.0, 191.0]).value)
        self.floor_filter = bool(p('floor_filter', False).value)
        self.lidar_height = float(p('lidar_height', 0.145).value)
        self.lidar_pitch = float(p('lidar_pitch_deg', 1.5).value)
        self.lidar_roll = float(p('lidar_roll_deg', 0.0).value)
        self.pitch_tol = float(p('pitch_tolerance_deg', 1.0).value)
        self.floor_clearance = float(p('floor_clearance', 0.02).value)
        self.floor_dropped = 0
        scan_in = p('scan_in', '/scan').value
        scan_out = p('scan_out', '/scan_filtered').value
        self.mask = None
        self.mask_key = None
        self.pub = self.create_publisher(LaserScan, scan_out, qos_profile_sensor_data)
        self.create_subscription(LaserScan, scan_in, self.on_scan, qos_profile_sensor_data)
        self.count = 0
        arcs = ', '.join(f'{a:.0f}-{b:.0f}' for a, b in self.arcs)
        self.get_logger().info(
            f'{scan_in} -> {scan_out}: blocking {arcs} deg (0 = ahead, 180 = behind), '
            f'and anything under {self.min_range} m')
        if self.floor_filter:
            limit = floor_limit(self.lidar_height, self.lidar_pitch, self.pitch_tol,
                                self.floor_clearance)
            self.get_logger().info(
                f'FLOOR FILTER ON: LiDAR {self.lidar_height * 100:.1f} cm high, '
                f'{self.lidar_pitch:.1f} deg nose-down +/- {self.pitch_tol:.1f}: readings more '
                f'than {limit:.2f} m AHEAD are dropped as possible floor; sides and rear kept')
        else:
            self.get_logger().info('Floor filter off (godspeed: floor_filter:=true to turn on)')

    def on_scan(self, msg: LaserScan):
        key = (msg.angle_min, msg.angle_increment, len(msg.ranges))
        if key != self.mask_key:                      # recompute only if the scan layout changes
            self.mask = blocked_mask(msg.angle_min, msg.angle_increment, len(msg.ranges), self.arcs)
            self.mask_key = key
        ranges = filter_ranges(msg.ranges, self.mask, self.min_range, self.max_range)
        if self.floor_filter:
            floor = floor_mask(msg.angle_min, msg.angle_increment, ranges, self.lidar_height,
                               self.lidar_pitch, self.lidar_roll, self.pitch_tol,
                               self.floor_clearance)
            ranges = [math.inf if f else r for r, f in zip(ranges, floor)]
            self.floor_dropped = sum(floor)
        msg.ranges = ranges
        if msg.intensities and len(msg.intensities) == len(msg.ranges):
            msg.intensities = [0.0 if b else v for v, b in zip(msg.intensities, self.mask)]
        self.pub.publish(msg)
        self.count += 1
        if self.count == 1:
            self.get_logger().info(
                f'First filtered scan published ({sum(self.mask)} of {len(self.mask)} beams blocked'
                + (f', {self.floor_dropped} more dropped as possible floor' if self.floor_filter else '')
                + ').')


def main():
    rclpy.init()
    node = ScanFilter()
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
