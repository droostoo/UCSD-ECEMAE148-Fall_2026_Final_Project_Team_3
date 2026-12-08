#!/usr/bin/env python3
"""
imu_plate.py - how the IMU's plate sits on the car, measured from a recording.

The IMU is screwed to a plate that is not exactly level with the car, so its accelerometer shows
a small tilt even on level ground. This measures that tilt. imu_attitude.py then uses it to give
the car's real pitch and roll, the slope of a ramp, and the car's own acceleration.

    python3 imu_plate.py <recording>            measure and print (changes nothing)
    python3 imu_plate.py <recording> --save     also write config/imu_plate.yaml, which
                                                imu_attitude.py reads at the next launch
    python3 imu_plate.py --selftest             made-up data with a known answer (runs anywhere)

What to record, with the launch running (ros2 bag record /imu/data /odometry/local -o <name>):
    1. car on a hard flat floor, hands off, 20 s
    2. lift it, turn it HALF a turn, put it down in the same place, hands off, 20 s
    3. turn it a QUARTER turn more, hands off, 20 s   (the third stand gives a check figure)
    4. optional, outside: three hard launches and stops in a straight line. That checks which
       way the IMU faces on the car (expected: backward, 180 degrees).

How it works: standing still, the accelerometer reads only gravity, so it shows which way is up
as the IMU sees it. Up is off for two reasons: the plate's tilt, which is the same whichever way
the car faces, and the floor's own slope, which swings round as the car is turned. Turning the
car tells the two apart.

What it cannot do: tell the plate's tilt from the accelerometer's own zero error (for a chip of
this kind, around one degree). Both shift the readings the same way, and the correction made
from this measurement removes both together.
"""
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SAVE_AS = os.path.join(HERE, 'config', 'imu_plate.yaml')
DEG = math.pi / 180.0


def rot(yaw, pitch, roll):
    """car <- IMU rotation for a mount given as in SENSOR_MOUNTS (yaw left, pitch nose down, roll right side down)."""
    cy, sy, cp, sp, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def find_stands(t, gyro, accel, speed=None, min_s=5.0, block_s=0.25, gyro_quiet=0.4 * DEG, gyro_mean=1.0 * DEG,
                accel_quiet=0.30, same=0.20):
    """Stretches where the car did not move at all. -> list of (first index, last index).
    Still = gyro and accelerometer quiet, the accelerometer reading the same throughout (a steady
    launch is quiet too, but reads differently), and the wheels stopped if `speed` (per sample) is given."""
    dt = float(np.median(np.diff(t)))
    n = max(4, int(round(block_s / dt)))
    blocks = len(t) // n
    out, start, mean = [], None, None

    def close(b):
        i0, i1 = (start + 2) * n, (b - 2) * n              # drop half a second at each end
        if i1 > i0 and t[i1 - 1] - t[i0] >= min_s:
            out.append((i0, i1))

    for b in range(blocks + 1):
        q = False
        if b < blocks:
            g, a = gyro[b * n:(b + 1) * n], accel[b * n:(b + 1) * n]
            q = (g.std(axis=0).max() < gyro_quiet and np.abs(g.mean(axis=0)).max() < gyro_mean and
                 a.std(axis=0).max() < accel_quiet)
            if q and speed is not None and np.abs(speed[b * n:(b + 1) * n]).max() > 0.05:
                q = False
            if q and start is not None and np.abs(a.mean(axis=0) - mean).max() > same:
                close(b + 2)                                # quiet, but a different reading: that stand is over
                start = None
        if q and start is None:
            start, mean = b, a.mean(axis=0)
        elif q:
            mean = mean + (a.mean(axis=0) - mean) / (b - start + 1)
        elif start is not None:
            close(b)
            start = None
    return out


def solve(ups, headings):
    """ups: unit 'up' vectors in the IMU frame, one per stand. headings: how far the car was turned
    at each stand (rad, left positive). -> (plate tilt x, y; floor slope x, y; fit error in rad)."""
    rows, rhs = [], []
    for u, psi in zip(ups, headings):
        c, s = math.cos(psi), math.sin(psi)
        rows += [[1, 0, c, s], [0, 1, -s, c]]              # seen = plate + floor turned back by the heading
        rhs += [u[0], u[1]]
    a, b = np.array(rows, float), np.array(rhs, float)
    x = np.linalg.lstsq(a, b, rcond=None)[0]
    err = float(np.sqrt(np.mean((a @ x - b) ** 2))) if len(ups) > 2 else float('nan')
    return x[:2], x[2:], err


def measure(t, gyro, accel, speed=None, mount_yaw=math.pi):
    """t (s), gyro (n,3 rad/s), accel (n,3 m/s2) in the IMU's own frame; speed (m,2): time, wheel speed.
    -> dict of results, or a dict with 'problem'."""
    dt = np.diff(t, prepend=t[0])
    heading = np.cumsum(gyro[:, 2] * dt)
    wheels = np.interp(t, speed[:, 0], speed[:, 1]) if speed is not None and len(speed) > 20 else None
    found = find_stands(t, gyro, accel, wheels)
    # stands made without turning the car between them are one stand
    stands = []
    for i0, i1 in found:
        psi = float(np.mean(heading[i0:i1]))
        if stands and abs(psi - stands[-1]['heading']) < 20 * DEG:
            s = stands[-1]
            s['sum'] += accel[i0:i1].sum(axis=0)
            s['n'] += i1 - i0
            s['seconds'] += t[i1 - 1] - t[i0]
        else:
            stands.append({'heading': psi, 'sum': accel[i0:i1].sum(axis=0), 'n': i1 - i0,
                           'seconds': t[i1 - 1] - t[i0], 'at': t[i0]})
    r = {'stands': stands, 'seconds': float(t[-1] - t[0])}
    if len(stands) < 2:
        n = max(4, int(round(0.25 / float(np.median(np.diff(t))))))
        k = len(t) // n
        g = np.array([gyro[i * n:(i + 1) * n].std(axis=0).max() for i in range(k)]) / DEG
        a = np.array([accel[i * n:(i + 1) * n].std(axis=0).max() for i in range(k)])
        r['problem'] = ('found %d still stand(s); two are needed, with the car turned half a turn between them. '
                        'Still means hands off for 5 s or more.\n  (for the record: at its quietest the gyro shook '
                        '%.2f deg/s and the accelerometer %.2f m/s2; still is counted below 0.40 and 0.30. The car '
                        'was turned %.0f deg in all.)'
                        % (len(stands), np.percentile(g, 10), np.percentile(a, 10), (heading[-1] - heading[0]) / DEG))
        return r
    means = [s['sum'] / s['n'] for s in stands]
    ups = [m / np.linalg.norm(m) for m in means]
    turns = [s['heading'] - stands[0]['heading'] for s in stands]
    wrap = lambda x: (x + math.pi) % (2 * math.pi) - math.pi
    r['spread'] = max(abs(wrap(a - b)) for a in turns for b in turns)
    if r['spread'] < 60 * DEG:
        r['problem'] = ('the car was turned only %.0f degrees between stands. Turn it half a turn.' % (r['spread'] / DEG))
        return r
    plate, floor, err = solve(ups, turns)
    zc = np.array([plate[0], plate[1], math.sqrt(max(1e-9, 1 - plate[0] ** 2 - plate[1] ** 2))])   # the car's up, as the IMU sees it
    r['pitch'] = -math.asin(zc[0])                          # SENSOR_MOUNTS convention
    r['roll'] = math.atan2(zc[1], zc[2])
    r['fit_error'] = err
    r['floor_slope'] = float(np.hypot(*floor))
    r['rest_g'] = float(np.mean([np.linalg.norm(m) for m in means]))
    r['turns'] = turns
    normal = rot(mount_yaw, r['pitch'], r['roll'])[:, 2]    # the plate's own up, in the car's frame
    r['front_lower'] = math.asin(normal[0])                 # + = the plate's front edge is lower than its back
    r['left_lower'] = math.asin(normal[1])                  # + = the plate's left edge is lower than its right
    # which way the IMU faces: while the wheels speed up, the accelerometer is pushed along the car's forward
    if speed is not None and len(speed) > 20:
        v = np.interp(t, speed[:, 0], speed[:, 1])
        k = max(1, int(round(0.1 / float(np.median(np.diff(t))))))
        box = np.ones(2 * k + 1) / (2 * k + 1)
        v = np.convolve(np.pad(v, k, mode='edge'), box, mode='valid')
        a = np.zeros_like(v)
        a[k:-k] = (v[2 * k:] - v[:-2 * k]) / (t[2 * k:] - t[:-2 * k])
        level = accel - r['rest_g'] * zc                    # what is left when gravity on level ground is taken off
        lx = np.convolve(np.pad(level[:, 0], k, mode='edge'), box, mode='valid')
        ly = np.convolve(np.pad(level[:, 1], k, mode='edge'), box, mode='valid')
        use = (np.abs(v) > 0.3) & (np.abs(a) > 0.8)
        r['launch_seconds'] = float(use.sum() * np.median(np.diff(t)))
        if r['launch_seconds'] >= 1.0 and (a[use] > 0).any() and (a[use] < 0).any():
            m = np.column_stack([a[use], np.ones(use.sum())])
            dx = np.linalg.lstsq(m, lx[use], rcond=None)[0][0]
            dy = np.linalg.lstsq(m, ly[use], rcond=None)[0][0]
            r['yaw_seen'] = (-math.atan2(dy, dx)) % (2 * math.pi)
            r['accel_ratio'] = float(math.hypot(dx, dy))     # body acceleration per unit of wheel acceleration
    return r


def show(r, name=''):
    print('%s: %.0f s' % (name or 'recording', r['seconds']))
    for i, s in enumerate(r['stands']):
        turn = (s['heading'] - r['stands'][0]['heading']) / DEG
        print('  stand %d: %4.0f s still, car turned %+5.0f deg' % (i + 1, s['seconds'], turn))
    if 'problem' in r:
        print('\nNO RESULT: ' + r['problem'])
        return False
    side = lambda x, pos, neg: '%.2f deg %s' % (abs(x) / DEG, pos if x >= 0 else neg)
    print('\nThe plate, as it sits on the car:')
    print('  front to back:  ' + side(r['front_lower'], 'lower at the front', 'lower at the back'))
    print('  side to side:   ' + side(r['left_lower'], 'lower on the left', 'lower on the right'))
    print('  (the floor itself slopes %.2f deg; standing still the accelerometer reads %.3f m/s2 = %.3f g)'
          % (r['floor_slope'] / DEG, r['rest_g'], r['rest_g'] / 9.80665))
    if r['fit_error'] == r['fit_error']:
        e = r['fit_error'] / DEG
        print('  check: the %d stands agree to %.2f deg  %s' % (len(r['stands']), e,
              'OK' if e < 0.15 else 'LOOK: over 0.15. Floor not flat, or the car rocked. Record again.'))
    else:
        print('  check: none possible with two stands. A third stand a quarter turn on gives one.')
    if r['spread'] < 150 * DEG:
        print('  LOOK: the car was turned %.0f deg at most. Half a turn (180) separates floor and plate best.' % (r['spread'] / DEG))
    total = math.hypot(r['front_lower'], r['left_lower']) / DEG
    if total > 6.0:
        print('  LOOK: %.1f deg in all is a lot for a plate. Is the IMU loose, or was the car on something?' % total)
    if 'yaw_seen' in r:
        off = ((r['yaw_seen'] - math.pi + math.pi) % (2 * math.pi) - math.pi) / DEG
        print('\nWhich way the IMU faces (from %.0f s of launches and stops): %.0f deg  (the mount says 180)  %s'
              % (r['launch_seconds'], r['yaw_seen'] / DEG, 'OK' if abs(off) < 8 else
                 'LOOK: over 8 deg from 180. Record straight launches again before believing it.'))
        print('  the car body gained %.2f of the speed the wheels gained (under 1 = wheels spinning or locking)' % r['accel_ratio'])
    else:
        print('\nWhich way the IMU faces: not checked (no hard launches and stops in this recording).')
    print('\nIn the terms of SENSOR_MOUNTS (fusion.launch.py):  pitch %+.4f rad, roll %+.4f rad' % (r['pitch'], r['roll']))
    return True


def save(r, source, path=SAVE_AS):
    text = ('# Written by imu_plate.py on %s from %s.\n'
            '# %d stands, floor slope %.2f deg, stands agree to %s.\n'
            '# Read by imu_attitude.py at launch. Delete this file to go back to "plate level".\n'
            'imu_attitude:\n'
            '  ros__parameters:\n'
            '    plate_pitch: %.5f       # rad = %+.2f deg  (SENSOR_MOUNTS convention)\n'
            '    plate_roll: %.5f        # rad = %+.2f deg\n'
            '    rest_g: %.4f             # m/s2 the accelerometer reads standing still\n'
            '    plate_source: "%s, %s"\n'
            % (time.strftime('%Y-%m-%d %H:%M'), source, len(r['stands']), r['floor_slope'] / DEG,
               ('%.2f deg' % (r['fit_error'] / DEG)) if r['fit_error'] == r['fit_error'] else 'not checked (two stands)',
               r['pitch'], r['pitch'] / DEG, r['roll'], r['roll'] / DEG, r['rest_g'],
               os.path.basename(source.rstrip('/')), time.strftime('%Y-%m-%d')))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(text)
    return path


def load(bag):
    import rosbag2_py
    import yaml
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    want = {'/imu/data': 'sensor_msgs/msg/Imu', '/odometry/local': 'nav_msgs/msg/Odometry', '/odom': 'nav_msgs/msg/Odometry'}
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
    imu, speed, t0 = [], {'/odometry/local': [], '/odom': []}, None
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        t0 = t_ns if t0 is None else t0
        m = deserialize_message(data, cls[topic])
        if topic == '/imu/data':
            s = m.header.stamp.sec * 1e9 + m.header.stamp.nanosec        # the chip's own timing, not when it was recorded
            g, a = m.angular_velocity, m.linear_acceleration
            imu.append(((s if s > 0 else t_ns) * 1e-9, g.x, g.y, g.z, a.x, a.y, a.z, t_ns * 1e-9))
        else:
            speed[topic].append((t_ns * 1e-9, m.twist.twist.linear.x))
    imu = np.array(imu).reshape(-1, 8)
    sp = np.array(speed['/odometry/local'] or speed['/odom']).reshape(-1, 2)
    if len(imu):
        shift = float(np.median(imu[:, 7] - imu[:, 0]))     # put the IMU's clock on the recording's
        imu[:, 0] += shift
        t_start = imu[0, 0]
        imu[:, 0] -= t_start
        if len(sp):
            sp[:, 0] -= t_start
    return imu, (sp if len(sp) else None)


def make(pitch=-1.5 * DEG, roll=0.8 * DEG, yaw=math.pi, floor=(0.012, -0.008), turns=(0, 180, 270), stand_s=15.0,
         launches=3, bias=(0.0, 0.0, 0.0), hz=104.0, seed=0, g=9.81, scale_z=1.03):
    """A made-up recording: stands on a sloping floor, the car carried round between them, then launches."""
    rng = np.random.default_rng(seed)
    r_ci = rot(yaw, pitch, roll)
    n_floor = np.array([floor[0], floor[1], math.sqrt(1 - floor[0] ** 2 - floor[1] ** 2)])
    gyro, accel, speed = [], [], []

    def rz(a):
        return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])

    def add(up_car, w_car, a_car, v, n=1):
        for _ in range(n):
            f = r_ci.T @ (np.asarray(a_car) + g * up_car)
            f = f * np.array([1, 1, scale_z]) + np.asarray(bias)
            gyro.append(r_ci.T @ np.asarray(w_car) + rng.normal(0, 0.05 * DEG, 3))
            accel.append(f + rng.normal(0, 0.03, 3))
            speed.append(v)

    heading = 0.0
    for k, turn in enumerate(turns):
        target = turn * DEG
        if k:                                               # carried by hand: turning, rocking
            steps = int(4.0 * hz)
            for i in range(steps):
                heading += (target - turns[k - 1] * DEG) / steps
                rock = 0.15 * math.sin(i / 20.0)
                up = rz(-heading) @ n_floor + np.array([rock, 0.5 * rock, 0])
                add(up / np.linalg.norm(up), [3 * DEG * math.cos(i / 20.0), 2 * DEG, (target - turns[k - 1] * DEG) / 4.0],
                    rng.normal(0, 0.4, 3), 0.0)
        add(rz(-target) @ n_floor, [0, 0, 0], [0, 0, 0], 0.0, int(stand_s * hz))
    up = rz(-heading) @ n_floor
    v = 0.0
    for _ in range(launches):
        for a, secs in ((3.0, 1.2), (0.0, 0.5), (-4.0, 0.9), (0.0, 1.0)):
            for _ in range(int(secs * hz)):
                v = max(0.0, v + a / hz)
                body = 0.85 * a if v > 0 else 0.0           # wheels slip: the body gains less than the wheels
                add(up, [0, 0, 0], [body, 0, 0], v)
    t = np.arange(len(gyro)) / hz
    return t, np.array(gyro), np.array(accel), np.column_stack([t, np.array(speed) + rng.normal(0, 0.01, len(t))])


def selftest():
    bad = []
    t, gy, ac, sp = make()
    r = measure(t, gy, ac, sp)
    show(r, 'made-up recording (plate set to pitch -1.50, roll +0.80 deg; floor sloping 0.83 deg; IMU facing 180)')
    if 'problem' in r or abs(r['pitch'] / DEG + 1.5) > 0.1 or abs(r['roll'] / DEG - 0.8) > 0.1:
        bad.append('plate tilt')
    if 'yaw_seen' not in r or abs(r['yaw_seen'] / DEG - 180) > 3:
        bad.append('facing')
    if abs(r.get('floor_slope', 0) / DEG - math.degrees(math.hypot(0.012, 0.008))) > 0.05:
        bad.append('floor slope')
    print('\nSELF-TEST %s' % ('PASS' if not bad else 'FAIL: ' + ', '.join(bad)))
    return 1 if bad else 0


def main(argv):
    if len(argv) < 2 or argv[1] in ('-h', '--help'):
        print(__doc__)
        return 0
    if argv[1] == '--selftest':
        return selftest()
    bag = argv[1].rstrip('/')
    imu, speed = load(bag)
    if len(imu) < 500:
        print('%s: needs /imu/data (found %d messages). Was the launch running with imu:=true while recording?' % (bag, len(imu)))
        return 1
    r = measure(imu[:, 0], imu[:, 1:4], imu[:, 4:7], speed)
    if not show(r, os.path.basename(bag)):
        return 1
    if '--save' in argv:
        print('\nSaved: %s\nimu_attitude.py uses it from the next launch.' % save(r, bag))
    else:
        print('\nNothing saved. Run again with --save to keep it for imu_attitude.py.')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
