#!/usr/bin/env python3
"""
scan_check.py - how much did the car REALLY turn between two moments of the drive?

It answers that from the LiDAR alone: no wheels, no SLAM, no map. It takes the scan
at moment A and the scan at moment B and tries every rotation (and shift) of B to
find the one where B's walls land on A's walls. That rotation is how much the car's
heading changed between A and B. Each replay's claim for the same two moments is
printed next to it, so you can see which replays agree with the LiDAR.

    python3 scan_check.py                    # start vs end, and the two disputed turns
    python3 scan_check.py --pair 30 60       # any two moments (seconds into the drive)

"score" is the share of B's points that land on A's walls at the best fit. Trust a
result when its score is high and clearly above the runner-up. Rooms with square
corners can also fit at 90 or 180 degrees off, which is why the runner-up is shown.
"""
import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
RES = 0.05            # m per grid cell
HALF = 12.0           # grid covers +/- this many metres


def scan_points(ranges, angle_min, angle_increment, lo=0.3, hi=9.0):
    r = np.asarray(ranges, dtype=float)
    a = angle_min + angle_increment * np.arange(len(r))
    ok = np.isfinite(r) & (r > lo) & (r < hi)
    return np.column_stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])])


def wall_grid(points, grow=2):
    """Boolean grid with a True blob around every point (grow cells each way)."""
    n = int(2 * HALF / RES)
    g = np.zeros((n, n), dtype=bool)
    idx = np.floor((points + HALF) / RES).astype(int)
    idx = idx[(idx >= 0).all(axis=1) & (idx < n).all(axis=1)]
    g[idx[:, 0], idx[:, 1]] = True
    out = g.copy()
    for dx in range(-grow, grow + 1):
        for dy in range(-grow, grow + 1):
            out |= np.roll(np.roll(g, dx, axis=0), dy, axis=1)
    return out


def best_shift(grid, pts, shifts):
    """Best share of pts that land on walls over all shifts -> (score, (dx, dy))."""
    n = grid.shape[0]
    ix = np.floor((pts[:, 0][None, :] + shifts[:, 0][:, None] + HALF) / RES).astype(int)
    iy = np.floor((pts[:, 1][None, :] + shifts[:, 1][:, None] + HALF) / RES).astype(int)
    ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
    hits = grid[np.clip(ix, 0, n - 1), np.clip(iy, 0, n - 1)] & ok
    score = hits.sum(axis=1) / len(pts)
    i = int(np.argmax(score))
    return float(score[i]), (float(shifts[i, 0]), float(shifts[i, 1]))


def rotate(pts, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return pts @ np.array([[c, s], [-s, c]])


def match(a_pts, b_pts, max_shift=4.0):
    """-> list of (score, rotation_deg, (dx, dy)) for the best few distinct rotations.

    rotation = heading at B minus heading at A, in -180..180 (+ = turned left)."""
    grid = wall_grid(a_pts)
    s = np.arange(-max_shift, max_shift + 1e-6, 0.15)
    coarse = np.array([(x, y) for x in s for y in s])
    results = []
    for deg in range(-180, 180, 3):
        score, shift = best_shift(grid, rotate(b_pts, deg), coarse)
        results.append((score, float(deg), shift))
    results.sort(reverse=True)
    peaks = []
    for score, deg, shift in results:
        if all(abs((deg - p[1] + 180) % 360 - 180) > 25 for p in peaks):
            peaks.append((score, deg, shift))
        if len(peaks) == 3:
            break
    fine_grid = wall_grid(a_pts, grow=1)
    refined = []
    for score, deg, shift in peaks:                     # refine each peak: 0.5 deg, 5 cm
        f = np.arange(-0.2, 0.2 + 1e-6, 0.05)
        local = np.array([(shift[0] + x, shift[1] + y) for x in f for y in f])
        best = max((best_shift(fine_grid, rotate(b_pts, deg + d), local) + (deg + d,)
                    for d in np.arange(-3.0, 3.01, 0.5)), key=lambda r: r[0])
        refined.append((best[0], (best[2] + 180) % 360 - 180, best[1]))
    refined.sort(reverse=True)
    return refined


def read_scans(bag, topic):
    """-> list of (t_seconds, points) for every scan in the recording."""
    import yaml
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import LaserScan
    storage = 'mcap'
    try:
        with open(os.path.join(bag, 'metadata.yaml')) as f:
            storage = yaml.safe_load(f)['rosbag2_bagfile_information']['storage_identifier']
    except Exception:
        pass
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id=storage),
                rosbag2_py.ConverterOptions(input_serialization_format='cdr',
                                            output_serialization_format='cdr'))
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    scans = []
    while reader.has_next():
        _, data, t_ns = reader.read_next()
        m = deserialize_message(data, LaserScan)
        scans.append((t_ns * 1e-9, scan_points(m.ranges, m.angle_min, m.angle_increment)))
    return scans


def claims(root, t_a, t_b):
    """Each replay's heading change between two recording times -> {name: deg}."""
    sys.path.insert(0, HERE)
    from compare_paths import load
    out = {}
    if not os.path.isdir(root):
        return out
    for name in sorted(os.listdir(root)):
        if not os.path.exists(os.path.join(root, name, 'trajectory.csv')):
            continue
        r = load(os.path.join(root, name))
        if r and r[1][0] <= t_a + 3 and r[1][-1] >= t_b - 3:
            d = math.degrees(np.interp(t_b, r[1], r[4]) - np.interp(t_a, r[1], r[4]))
            out[name] = (d + 180) % 360 - 180
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', default='/home/projects/bags/apartment_dec02')
    ap.add_argument('--root', default='/home/projects/replays')
    ap.add_argument('--topic', default='/scan_filtered')
    ap.add_argument('--pair', nargs=2, type=float, action='append',
                    help='two moments in seconds into the drive (can be given more than once)')
    a = ap.parse_args()
    scans = read_scans(a.bag, a.topic)
    if len(scans) < 20:
        sys.exit(f'Only {len(scans)} scans on {a.topic} in {a.bag}.')
    t0, t_end = scans[0][0], scans[-1][0]
    times = np.array([s[0] for s in scans])
    pairs = a.pair or [(1.0, t_end - t0 - 1.0), (30.0, 60.0), (115.0, 150.0)]
    print(f'{len(scans)} scans, drive length {t_end - t0:.0f} s. + = turned left, - = turned right.\n')
    for sa, sb in pairs:
        ia = int(np.argmin(np.abs(times - (t0 + sa))))
        ib = int(np.argmin(np.abs(times - (t0 + sb))))
        found = match(scans[ia][1], scans[ib][1])
        score, deg, shift = found[0]
        print(f'From {sa:.0f} s to {sb:.0f} s into the drive:')
        print(f'  LiDAR says the car turned {deg:+6.1f} deg and the LiDAR moved '
              f'{math.hypot(*shift):.2f} m   (score {score:.2f})')
        for s2, d2, _ in found[1:]:
            print(f'      runner-up fit: {d2:+6.1f} deg (score {s2:.2f})')
        sure = len(found) < 2 or score - found[1][0] > 0.10
        print('      ' + ('clear result' if sure and score > 0.5 else
                          'NOT a clear result: the runner-up is too close or the fit is poor'))
        for name, d in claims(a.root, times[ia], times[ib]).items():
            off = (d - deg + 180) % 360 - 180
            print(f'      {name:22s} says {d:+7.1f} deg   ({off:+6.1f} from the LiDAR)')
        print()


if __name__ == '__main__':
    main()
