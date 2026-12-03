#!/usr/bin/env python3
"""
gps_report.py - what an outdoor recording says about the GPS fusion and the wheels.

    python3 gps_report.py                              # /home/projects/bags/outdoor_dec02
    python3 gps_report.py /home/projects/bags/other

Reads the recording directly (nothing is replayed, the car is not needed) and prints:
  1. GPS quality: fix type, rate, how accurate the receiver claims to be
  2. The drive: length, speed, size of the area, start-to-end distance
  3. Wheels vs GPS: what the wheels would still need multiplying by to agree with GPS
     (x1.00 = they agree), and how far the wheels alone drift from GPS over the drive.
     The drive is cut into pieces of at least 3 m between GPS fixes. For the pieces
     driven straight, their length and the change of direction from one to the next
     are compared with what the wheels say for the same moments. Outdoors GPS is an independent
     reference, unlike the indoor fit, which leaned on SLAM.
  4. Fusion vs GPS: how far the fused position sits from the raw GPS, and how
     the fused heading compares with the GPS direction of travel
Also saves <recording>_report.png: GPS fixes (dots), fused path, wheels-only path.
"""
import math
import os
import sys

import numpy as np

CHORD = 3.0      # m: minimum length of a straight piece between GPS fixes


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def load(bag):
    """-> dict of numpy arrays, one per topic, time in seconds from the first message."""
    import yaml
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    storage = 'mcap'
    try:
        with open(os.path.join(bag, 'metadata.yaml')) as f:
            storage = yaml.safe_load(f)['rosbag2_bagfile_information']['storage_identifier']
    except Exception:
        pass
    want = {'/fix': 'sensor_msgs/msg/NavSatFix', '/odometry/gps': 'nav_msgs/msg/Odometry',
            '/odometry/global': 'nav_msgs/msg/Odometry', '/odometry/local': 'nav_msgs/msg/Odometry',
            '/gps/heading': 'sensor_msgs/msg/Imu', '/vel': 'geometry_msgs/msg/TwistStamped'}
    cls = {t: get_message(n) for t, n in want.items()}
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id=storage),
                rosbag2_py.ConverterOptions(input_serialization_format='cdr',
                                            output_serialization_format='cdr'))
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(want)))
    rows = {t: [] for t in want}
    t0 = None
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        t0 = t_ns if t0 is None else t0
        t = (t_ns - t0) * 1e-9
        m = deserialize_message(data, cls[topic])
        if topic == '/fix':
            rows[topic].append((t, m.latitude, m.longitude, m.status.status,
                                math.sqrt(max(m.position_covariance[0], 0.0))))
        elif topic == '/gps/heading':
            rows[topic].append((t, yaw_of(m.orientation),
                                math.sqrt(max(m.orientation_covariance[8], 0.0))))
        elif topic == '/vel':
            rows[topic].append((t, math.hypot(m.twist.linear.x, m.twist.linear.y)))
        else:
            p = m.pose.pose
            rows[topic].append((t, p.position.x, p.position.y, yaw_of(p.orientation),
                                m.twist.twist.linear.x))
    return {t: np.array(r, dtype=float).reshape(len(r), -1) for t, r in rows.items()}


def at(times, track, col):
    """Value of column `col` of a (t, ...) track at the given times."""
    return np.interp(times, track[:, 0], track[:, col])


def chords(gps, wheels, min_len=CHORD):
    """Cut the drive into pieces between GPS fixes at least min_len long.

    -> rows of (gps length, wheel length, gps direction, wheel heading at the middle
       (unwrapped), wheel turn during the piece, middle time)"""
    wx, wy = at(gps[:, 0], wheels, 1), at(gps[:, 0], wheels, 2)
    yaw = np.column_stack([wheels[:, 0], np.unwrap(wheels[:, 3])])
    out, i = [], 0
    for j in range(1, len(gps)):
        dg = math.hypot(gps[j, 1] - gps[i, 1], gps[j, 2] - gps[i, 2])
        if dg >= min_len:
            ta, tb = gps[i, 0], gps[j, 0]
            out.append((dg, math.hypot(wx[j] - wx[i], wy[j] - wy[i]),
                        math.atan2(gps[j, 2] - gps[i, 2], gps[j, 1] - gps[i, 1]),
                        float(at((ta + tb) / 2, yaw, 1)), float(at(tb, yaw, 1) - at(ta, yaw, 1)),
                        (ta + tb) / 2))
            i = j
    return np.array(out).reshape(len(out), 6)


def wheel_scales(c, straight_deg=8.0):
    """Distance and turn scale of the wheels against GPS.

    Only pieces the car drove straight are used. Distance: GPS length over wheel
    length of those pieces. Turns: the change of GPS direction from one straight
    piece to the next, against the change of wheel heading between the same two."""
    if len(c) < 4:
        return None
    st = c[(np.abs(c[:, 4]) < math.radians(straight_deg)) & (c[:, 1] > 0.5 * CHORD)]
    if len(st) < 4:
        return None
    out = {'dist': float(st[:, 0].sum() / st[:, 1].sum()), 'pieces': len(st)}
    turn_w = np.diff(st[:, 3])
    turn_g = turn_w + np.array([wrap(wrap(b - a) - w) for a, b, w in zip(st[:-1, 2], st[1:, 2], turn_w)])
    sel = np.abs(turn_w) > math.radians(15)

    def slope(m):
        if m.sum() < 3:
            return None, None
        k = float(np.dot(turn_w[m], turn_g[m]) / np.dot(turn_w[m], turn_w[m]))
        res = turn_g[m] - k * turn_w[m]
        return k, float(np.sqrt(np.mean(res ** 2) / np.dot(turn_w[m], turn_w[m])))
    out['turn'], out['turn_err'] = slope(sel)
    out['left'], out['left_err'] = slope(sel & (turn_w > 0))
    out['right'], out['right_err'] = slope(sel & (turn_w < 0))
    out['turns'] = int(sel.sum())
    return out


def align(src, dst):
    """Best rotation + shift taking 2D points src onto dst -> (R, t)."""
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    h = (src - cs).T @ (dst - cd)
    ang = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
    r = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    return r, cd - r @ cs


def draw(path, gps, fused, wheels_xy):
    try:
        import cv2
    except ImportError:
        return False
    pts = np.vstack([gps[:, 1:3], fused[:, 1:3], wheels_xy])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    scale, pad = 900.0 / max((hi - lo).max(), 1.0), 40
    size = ((hi - lo) * scale).astype(int) + 2 * pad
    img = np.full((size[1] + 80, max(size[0], 520), 3), 255, np.uint8)
    px = lambda xy: np.column_stack([(xy[:, 0] - lo[0]) * scale + pad,
                                     size[1] - pad - (xy[:, 1] - lo[1]) * scale]).astype(np.int32)
    cv2.polylines(img, [px(wheels_xy).reshape(-1, 1, 2)], False, (40, 140, 240), 2)
    cv2.polylines(img, [px(fused[:, 1:3]).reshape(-1, 1, 2)], False, (200, 80, 30), 2)
    for p in px(gps[:, 1:3]):
        cv2.circle(img, (int(p[0]), int(p[1])), 3, (60, 60, 60), -1)
    bar = 10.0 * scale
    cv2.line(img, (pad, size[1] + 20), (pad + int(bar), size[1] + 20), (0, 0, 0), 2)
    cv2.putText(img, '10 m', (pad + int(bar) + 8, size[1] + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    for i, (label, col) in enumerate((('GPS fixes (dots)', (60, 60, 60)), ('fused position', (200, 80, 30)),
                                      ('wheels only, lined up at the start', (40, 140, 240)))):
        cv2.putText(img, label, (pad + 160 * i + (60 if i else 0), size[1] + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    cv2.imwrite(path, img)
    return True


def report(d, png=None):
    fix, gps, fused, wheels = d['/fix'], d['/odometry/gps'], d['/odometry/global'], d['/odometry/local']
    head, vel = d['/gps/heading'], d['/vel']
    print('1. GPS')
    if len(fix):
        dur = fix[-1, 0] - fix[0, 0]
        kinds = {int(k): int((fix[:, 3] == k).sum()) for k in np.unique(fix[:, 3])}
        print(f'   {len(fix)} fixes in {dur:.0f} s ({len(fix) / max(dur, 1):.1f} per second); fix type: '
              + ', '.join(f'{k} x{n}' for k, n in kinds.items()) + '  (-1 none, 0 plain, 1 or 2 corrected)')
        print(f'   receiver\'s own accuracy claim: {np.median(fix[:, 4]):.1f} m typical, {fix[:, 4].max():.1f} m worst')
    if len(gps) < 5 or len(wheels) < 50:
        print('   Not enough GPS positions on /odometry/gps or wheel data to go further.')
        return
    step = np.hypot(np.diff(gps[:, 1]), np.diff(gps[:, 2]))
    box = gps[:, 1:3].max(axis=0) - gps[:, 1:3].min(axis=0)
    print('\n2. The drive')
    print(f'   GPS path about {step[step > 0.3].sum():.0f} m, area {box[0]:.0f} m east-west by {box[1]:.0f} m north-south')
    print(f'   top speed: GPS {vel[:, 1].max() if len(vel) else float("nan"):.1f} m/s, wheels {np.abs(wheels[:, 4]).max():.1f} m/s')
    print(f'   start to end, by GPS: {math.hypot(gps[-1, 1] - gps[0, 1], gps[-1, 2] - gps[0, 2]):.1f} m apart '
          '(for information only; nothing below assumes you parked where you started)')

    print('\n3. Wheels measured against GPS')
    c = chords(gps, wheels)
    s = wheel_scales(c)
    if s is None:
        print('   Too few straight pieces of 3 m or more to measure.')
    else:
        f = lambda v, e=None: 'n/a' if v is None else f'x{v:.2f}' + ('' if e is None else f' (+/- {e:.2f})')
        print('   What the wheels would still need multiplying by to agree with GPS (x1.00 = they agree):')
        print(f'   distance: x{s["dist"]:.3f}  (from {s["pieces"]} straight pieces)')
        print(f'   turns:    {f(s["turn"], s["turn_err"])}  from {s["turns"]} turns between straights')
        print(f'             left {f(s["left"], s["left_err"])}, right {f(s["right"], s["right_err"])}')
        print('   The +/- is how sure the number is given GPS noise. More turns in the drive make it tighter.')
    n0 = max(int(np.searchsorted(np.cumsum(step), 20.0)) + 2, 6)
    w_gps = np.column_stack([at(gps[:, 0], wheels, 1), at(gps[:, 0], wheels, 2)])
    rot, shift = align(w_gps[:n0], gps[:n0, 1:3])
    dr = np.hypot(*(w_gps @ rot.T + shift - gps[:, 1:3]).T)
    print(f'   Wheels alone, lined up with GPS over the first 20 m and then left to run:')
    print(f'             typically {np.median(dr):.1f} m from the GPS, {dr[-1]:.1f} m at the end, worst {dr.max():.1f} m')

    print('\n4. Fused position against raw GPS')
    t = gps[:, 0]
    ok = (t >= fused[0, 0]) & (t <= fused[-1, 0])
    err = np.hypot(at(t[ok], fused, 1) - gps[ok, 1], at(t[ok], fused, 2) - gps[ok, 2])
    t_head = head[0, 0] if len(head) else None
    print(f'   distance between them: typical {np.median(err):.2f} m, 95% under {np.percentile(err, 95):.2f} m, worst {err.max():.2f} m')
    if t_head is not None:
        before, after = err[t[ok] < t_head], err[t[ok] >= t_head + 3]
        print(f'   first GPS heading arrived {t_head:.0f} s in ({len(head)} headings in total)')
        if len(before) and len(after):
            print(f'   before it: typical {np.median(before):.2f} m;  from 3 s after it: typical {np.median(after):.2f} m, worst {after.max():.2f} m')
        fy = np.array([wrap(a - b) for a, b in zip(at(head[:, 0], np.column_stack([fused[:, 0], np.unwrap(fused[:, 3])]), 1), head[:, 1])])
        late = np.degrees(fy[head[:, 0] >= t_head + 3])
        if len(late):
            print(f'   fused heading minus GPS direction of travel, on straights: typical {np.median(np.abs(late)):.1f} deg, worst {np.abs(late).max():.0f} deg')
    else:
        print('   NO GPS heading was ever produced: the car never drove straight above the speed gate.')
    jump = np.hypot(np.diff(fused[:, 1]), np.diff(fused[:, 2])) - 6.0 * np.diff(fused[:, 0])
    print(f'   sudden steps of the fused position over 0.3 m: {(jump > 0.3).sum()} (biggest {max(jump.max() + 0, 0):.2f} m beyond what speed explains)')

    if png and draw(png, gps, fused, wheels[:, 1:3] @ rot.T + shift):
        print(f'\nSaved {png}')


def main():
    bag = sys.argv[1] if len(sys.argv) > 1 else '/home/projects/bags/outdoor_dec02'
    if not os.path.isdir(bag):
        sys.exit(f'Recording not found: {bag}')
    print(f'Recording: {bag}\n')
    report(load(bag), bag.rstrip('/') + '_report.png')


if __name__ == '__main__':
    main()
