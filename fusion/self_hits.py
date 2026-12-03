#!/usr/bin/env python3
"""
self_hits.py - find which LiDAR angles hit the car itself.

Clear everything from within 50 cm of the car (hands too), then run:
    python3 self_hits.py
It reads 30 scans and lists every direction that sees something closer than
--near (default 0.30 m) in most of them. Those are parts of the car.
Put the arcs it finds (plus a couple of degrees) in scan_filter.blocked_arcs_deg
in config/fusion.yaml.
"""
import argparse
import math


def find_self_hits(scans, near, min_fraction):
    """scans: list of (angle_min, angle_increment, ranges).
    Returns [(deg, median_range, fraction_of_scans)] for beams that are
    consistently closer than `near`."""
    hits = {}
    for amin, inc, ranges in scans:
        seen = {}                                   # one (nearest) reading per degree per scan
        for i, r in enumerate(ranges):
            if math.isfinite(r) and 0.0 < r < near:
                deg = round((math.degrees(amin + i * inc) + 180) % 360 - 180)
                seen[deg] = min(r, seen.get(deg, r))
        for deg, r in seen.items():
            hits.setdefault(deg, []).append(r)
    out = []
    for deg, rs in sorted(hits.items()):
        frac = len(rs) / len(scans)
        if frac >= min_fraction:
            rs.sort()
            out.append((deg, rs[len(rs) // 2], frac))
    return out


def group_arcs(degs, gap=3):
    """Group nearby angles into arcs: [-162, -161, -160, 150, 151] -> [(-162, -160), (150, 151)]."""
    arcs = []
    for d in sorted(degs):
        if arcs and d - arcs[-1][1] <= gap:
            arcs[-1][1] = d
        else:
            arcs.append([d, d])
    if len(arcs) > 1 and arcs[0][0] + 360 - arcs[-1][1] <= gap:   # joins across 180 / -180
        first = arcs.pop(0)
        arcs[-1][1] = first[1] + 360
    return [tuple(a) for a in arcs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--near', type=float, default=0.30)
    ap.add_argument('--scans', type=int, default=30)
    ap.add_argument('--min-fraction', type=float, default=0.5)
    a = ap.parse_args()

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan
    rclpy.init()
    node = Node('self_hits')
    scans = []
    node.create_subscription(
        LaserScan, '/scan',
        lambda m: scans.append((m.angle_min, m.angle_increment, list(m.ranges))),
        qos_profile_sensor_data)
    print(f'Reading {a.scans} scans (keep everything 50 cm away from the car)...')
    while len(scans) < a.scans:
        rclpy.spin_once(node, timeout_sec=1.0)
    node.destroy_node()
    rclpy.shutdown()

    hits = find_self_hits(scans, a.near, a.min_fraction)
    if not hits:
        print(f'Nothing closer than {a.near} m in any direction.')
        return
    print(f'Directions that see something closer than {a.near} m '
          f'(0 = ahead, +90 = left, -90 = right, 180 = behind):')
    for deg, r, frac in hits:
        print(f'  {deg:5d} deg: {r:.2f} m  (in {frac * 100:.0f}% of scans)')
    print('Grouped into arcs:')
    for lo, hi in group_arcs([d for d, _, _ in hits]):
        print(f'  {lo} to {hi} deg')


if __name__ == '__main__':
    main()
