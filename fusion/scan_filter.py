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

Run (normally from mapping.launch.py):
    python3 scan_filter.py --ros-args -p blocked_arcs_deg:="[155.0, 205.0]"
blocked_arcs_deg is a flat list of start,end pairs in degrees, counter-clockwise:
[155, 205] blocks 25 deg either side of straight back.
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


class ScanFilter(Node):
    def __init__(self):
        super().__init__('scan_filter')
        p = self.declare_parameter
        self.min_range = float(p('min_range', 0.03).value)
        self.max_range = float(p('max_range', 12.0).value)
        self.arcs = parse_arcs(p('blocked_arcs_deg', [155.0, 205.0]).value)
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

    def on_scan(self, msg: LaserScan):
        key = (msg.angle_min, msg.angle_increment, len(msg.ranges))
        if key != self.mask_key:                      # recompute only if the scan layout changes
            self.mask = blocked_mask(msg.angle_min, msg.angle_increment, len(msg.ranges), self.arcs)
            self.mask_key = key
        msg.ranges = filter_ranges(msg.ranges, self.mask, self.min_range, self.max_range)
        if msg.intensities and len(msg.intensities) == len(msg.ranges):
            msg.intensities = [0.0 if b else v for v, b in zip(msg.intensities, self.mask)]
        self.pub.publish(msg)
        self.count += 1
        if self.count == 1:
            self.get_logger().info(
                f'First filtered scan published ({sum(self.mask)} of {len(self.mask)} beams blocked).')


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
