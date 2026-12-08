#!/usr/bin/env python3
"""
car_limits.py - how hard the car really accelerates, brakes and corners, from a recording.

    python3 car_limits.py /home/projects/bags/<recording>     (in the container)
    python3 car_limits.py --selftest                          (made-up drive, anywhere: checks the sums)

What to record (RC driving, `ros2 bag record -a`, open flat pavement, nobody near):
    1. stand still 5 s
    2. three times: full throttle from rest to top speed in a straight line, then full brake to a stop
    3. a steady circle about 2 m across the radius, slowly faster and faster until the car slides wide
Reads /odometry/local (wheel speed, turn rate from the gyro) and /imu/data (accelerometer) if it is there.

Two readings of each number:
    wheels  speed change of the wheels, and speed x turn rate. Wheels spin and lock, so launches and
            stops read too high here.
    IMU     the accelerometer: what the car body really did. Trust this one when both are shown.
            (Not yet corrected for the tilt of the IMU plate: a plate 1 degree off adds 0.17 m/s2.)
The navigator should use about 70% of what the car can do, so the last lines print those values.
"""
import math
import os
import sys

import numpy as np


def smooth(x, n):
    n = max(1, int(n))
    return np.convolve(np.pad(x, (n // 2, n - 1 - n // 2), mode='edge'), np.ones(n) / n, mode='valid')


def held(x, n):
    """The largest value that x stayed at or above for n samples in a row."""
    n = max(1, int(n))
    if len(x) < n:
        return 0.0
    windows = np.lib.stride_tricks.sliding_window_view(x, n)
    return float(windows.min(axis=1).max())


def analyse(odom, imu=None, hz=50.0):
    """odom: rows (t, speed, turn rate). imu: rows (t, ax, ay) in the IMU's own frame, or None.
    -> dict of results (m/s, m/s2)."""
    t = np.arange(odom[0, 0], odom[-1, 0], 1.0 / hz)
    v = smooth(np.interp(t, odom[:, 0], odom[:, 1]), 0.2 * hz)
    w = smooth(np.interp(t, odom[:, 0], odom[:, 2]), 0.2 * hz)
    k = int(0.1 * hz)
    a = np.zeros_like(v)
    a[k:-k] = (v[2 * k:] - v[:-2 * k]) / (2 * k / hz)
    out = {'seconds': float(t[-1] - t[0]), 'top': float(v.max()), 'moving': v > 0.5}
    out['accel_wheels'] = held(np.where(v > 0.3, a, 0.0), 0.4 * hz)
    out['brake_wheels'] = held(np.where(v > 0.3, -a, 0.0), 0.3 * hz)
    side = np.abs(v * w)
    out['side_wheels'] = held(np.where(v > 0.5, side, 0.0), 1.0 * hz)
    i = int(np.argmax(smooth(np.where(v > 0.5, side, 0.0), hz)))
    out['side_at'] = (float(v[i]), float(v[i] / max(abs(w[i]), 1e-6)))        # speed and radius where it cornered hardest
    if imu is not None and len(imu) > 100:
        ax = smooth(np.interp(t, imu[:, 0], imu[:, 1]), 0.2 * hz)
        ay = smooth(np.interp(t, imu[:, 0], imu[:, 2]), 0.2 * hz)
        still = (np.abs(v) < 0.02) & (np.abs(w) < 0.02)
        if still.sum() > hz:                               # what it reads standing still is tilt and offset: remove it
            ax, ay = ax - np.median(ax[still]), ay - np.median(ay[still])
            out['imu_zeroed'] = True
        # which way is forward for the IMU: the direction the readings point while the wheels speed up
        gain = (a > 0.8) & (v > 0.3)
        if gain.sum() > 0.3 * hz:
            ang = math.atan2(np.mean(ay[gain]), np.mean(ax[gain]))
            fwd = ax * math.cos(ang) + ay * math.sin(ang)
            lat = -ax * math.sin(ang) + ay * math.cos(ang)
            out['imu_forward_deg'] = math.degrees(ang)
            out['accel_imu'] = held(np.where(v > 0.3, fwd, 0.0), 0.4 * hz)
            out['brake_imu'] = held(np.where(v > 0.3, -fwd, 0.0), 0.3 * hz)
            out['side_imu'] = held(np.where(v > 0.5, np.abs(lat), 0.0), 1.0 * hz)
    return out


def show(r):
    print('recording: %.0f s, top speed %.2f m/s' % (r['seconds'], r['top']))
    row = lambda name, key: print('  %-34s wheels %5.2f m/s2   IMU %s' % (
        name, r[key + '_wheels'], ('%5.2f m/s2' % r[key + '_imu']) if key + '_imu' in r else '   (no reading)'))
    row('acceleration (held 0.4 s)', 'accel')
    row('braking (held 0.3 s)', 'brake')
    row('sideways in a turn (held 1 s)', 'side')
    print('  hardest cornering was at %.1f m/s on a %.1f m radius' % r['side_at'])
    if 'imu_forward_deg' in r:
        print('  the IMU sees forward at %.0f degrees in its own frame (180 expected: it is mounted facing back)'
              % (r['imu_forward_deg'] % 360))
    elif 'accel_imu' not in r:
        print('  no IMU reading: /imu/data missing, or no hard launch in the recording to find forward with')
    if r['top'] < 2.0 or r['accel_wheels'] < 1.0 or r['brake_wheels'] < 1.0:
        print('  LOOK: this does not look like full-throttle launches and full stops. Check the recording.')
    if r['side_wheels'] < 1.0:
        print('  LOOK: no hard cornering found. The circle test is missing or was too gentle.')
    best = lambda key: r.get(key + '_imu', r[key + '_wheels'])
    acc, brk, side = 0.7 * best('accel'), 0.7 * best('brake'), 0.7 * best('side')
    print('\nFor the navigator (70%% of the above, from the %s):' % ('IMU' if 'accel_imu' in r else 'wheels'))
    print('  class Car in nav_core.py:   a_acc = %.1f   a_brake = %.1f   a_lat = %.1f' % (acc, brk, side))
    print('  or when starting the node:  -p accel:=%.1f -p brake:=%.1f -p side_grip:=%.1f' % (acc, brk, side))
    print('  (a_lat is for the surface the circle was driven on. Grass needs its own circle.)')


def load(bag):
    import rosbag2_py
    import yaml
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    want = {'/odometry/local': 'nav_msgs/msg/Odometry', '/imu/data': 'sensor_msgs/msg/Imu'}
    storage = 'mcap'
    try:
        with open(os.path.join(bag, 'metadata.yaml')) as f:
            storage = yaml.safe_load(f)['rosbag2_bagfile_information']['storage_identifier']
    except Exception:
        pass
    cls = {t: get_message(n) for t, n in want.items()}
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id=storage),
                rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr'))
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(want)))
    odom, imu, t0 = [], [], None
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        t0 = t_ns if t0 is None else t0
        m = deserialize_message(data, cls[topic])
        if topic == '/imu/data':
            imu.append(((t_ns - t0) * 1e-9, m.linear_acceleration.x, m.linear_acceleration.y))
        else:
            odom.append(((t_ns - t0) * 1e-9, m.twist.twist.linear.x, m.twist.twist.angular.z))
    return np.array(odom).reshape(-1, 3), (np.array(imu).reshape(-1, 3) if imu else None)


def selftest():
    """A made-up drive with known numbers: launch at 3.0, brake at 4.0, circle at 3.1 sideways."""
    hz, rng = 100.0, np.random.default_rng(0)
    v, w = [0.0] * 500, [0.0] * 500
    for _ in range(3):
        v += list(np.arange(0, 4.0, 3.0 / hz)) + [4.0] * 100 + list(np.arange(4.0, 0, -4.0 / hz)) + [0.0] * 100
    w += [0.0] * (len(v) - len(w))
    ramp = list(np.linspace(0.5, 2.5, 600)) + [2.5] * 300          # the circle: radius 2 m, up to 2.5 m/s
    v += ramp
    w += [s / 2.0 for s in ramp]
    v, w = np.array(v), np.array(w)
    t = np.arange(len(v)) / hz
    a = np.gradient(v, 1.0 / hz)
    # the IMU faces backwards (180 degrees), sits 1 degree nose-down, and is noisy
    ax = -a + 9.81 * math.sin(math.radians(1.0)) + rng.normal(0, 0.3, len(v))
    ay = -(v * w) + rng.normal(0, 0.3, len(v))
    r = analyse(np.column_stack([t, v + rng.normal(0, 0.02, len(v)), w + rng.normal(0, 0.01, len(v))]),
                np.column_stack([t, ax, ay]))
    show(r)
    want = {'accel_wheels': 3.0, 'accel_imu': 3.0, 'brake_wheels': 4.0, 'brake_imu': 4.0, 'side_wheels': 3.125,
            'side_imu': 3.125}
    bad = [k for k, x in want.items() if abs(r.get(k, 0) - x) > 0.12 * x]
    bad += ['imu_forward_deg'] if abs((r.get('imu_forward_deg', 0) % 360) - 180) > 5 else []
    print('\nSELF-TEST %s' % ('PASS' if not bad else 'FAIL: ' + ', '.join(bad)))
    return 1 if bad else 0


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] in ('-h', '--help'):
        print(__doc__)
        sys.exit(0)
    if sys.argv[1] == '--selftest':
        sys.exit(selftest())
    odom, imu = load(sys.argv[1].rstrip('/'))
    if len(odom) < 200:
        sys.exit('%s: needs /odometry/local (found %d messages). Was the launch running while recording?'
                 % (sys.argv[1], len(odom)))
    show(analyse(odom, imu))
