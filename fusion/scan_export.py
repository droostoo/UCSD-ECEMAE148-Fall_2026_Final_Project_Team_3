#!/usr/bin/env python3
"""
scan_export.py - take the LiDAR scans and the car's motion out of a recording into one small file,
so the map can be worked on away from the car.                                    (new in v47)

    python3 scan_export.py <recording>
    python3 scan_export.py /home/projects/bags/plaza2
    python3 scan_export.py --selftest

Writes ONE file, /home/projects/maps/<recording name>_scans.npz (about 5 to 10 MB for 13 minutes):
    scan_*      every /scan_filtered (what SLAM is given): time, first angle, angle step, and the
                ranges in millimetres (0 = no reading)
    raw_*       the same for /scan (before the car's body and the floor are filtered out)
    local       /odometry/local: time, x, y, heading, speed, turn rate   (wheels + gyro, as driven)
    map         /odometry/map:   the same from localizer2 (SLAM + wheels + gyro + GPS), as driven
    wheels      /odom:           time, x, y, heading, speed, turn rate   (wheels only)
    gyro        /imu/data:       time, turn rate about the vertical (rad/s)
    slam        /slam/pose:      time, x, y, heading   (what SLAM said while driving)
    fix         /fix:            time, latitude, longitude, status, horizontal variance
Times are seconds from the first message. Reads only; the car's launch may be running or not.
"""
import argparse
import math
import os
import sys

import numpy as np

OUT_DIR = '/home/projects/maps'
TOPICS = {'/scan_filtered': 'scan', '/scan': 'raw', '/odometry/local': 'local', '/odometry/map': 'map', '/odom': 'wheels',
          '/imu/data': 'gyro', '/slam/pose': 'slam', '/fix': 'fix', '/car/pitch_deg': 'pitch'}


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def stamp_of(m, fallback):
    try:
        s = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        return s if s > 0 else fallback
    except AttributeError:
        return fallback


def pack_scans(scans):
    """[(t, angle_min, angle_increment, ranges in metres)] -> dict of arrays (ranges padded to one width)."""
    n = len(scans)
    width = max((len(s[3]) for s in scans), default=0)
    mm = np.zeros((n, width), np.uint16)
    for i, s in enumerate(scans):
        r = np.nan_to_num(np.asarray(s[3], np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        mm[i, :len(r)] = np.clip(np.round(r * 1000.0), 0, 65535)
    return dict(t=np.array([s[0] for s in scans]), angle_min=np.array([s[1] for s in scans], np.float32),
                angle_step=np.array([s[2] for s in scans], np.float32),
                count=np.array([len(s[3]) for s in scans], np.int16), mm=mm)


def read(bag):
    import rosbag2_py
    import yaml
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    with open(os.path.join(bag, 'metadata.yaml')) as f:
        meta = yaml.safe_load(f)['rosbag2_bagfile_information']
    have = {t['topic_metadata']['name']: t['topic_metadata']['type'] for t in meta['topics_with_message_count']
            if t['message_count']}
    topics = [t for t in TOPICS if t in have]
    if '/scan_filtered' not in have and '/scan' not in have:
        sys.exit('The recording has no /scan or /scan_filtered.')
    cls = {t: get_message(have[t]) for t in topics}
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id=meta.get('storage_identifier', 'mcap')),
                rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr'))
    reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
    rows = {name: [] for name in TOPICS.values()}
    t0 = s0 = None
    n = 0
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        m = deserialize_message(data, cls[topic])
        t0 = t_ns if t0 is None else t0
        arrive = (t_ns - t0) * 1e-9
        s = stamp_of(m, None)
        if s is not None and s0 is None:
            s0 = s - arrive
        t = arrive if s is None else s - s0                # the sensor's own time where it has one
        name = TOPICS[topic]
        if name in ('scan', 'raw'):
            rows[name].append((t, m.angle_min, m.angle_increment, np.asarray(m.ranges, np.float32)))
        elif name in ('local', 'map', 'wheels'):
            p, tw = m.pose.pose, m.twist.twist
            rows[name].append((t, p.position.x, p.position.y, yaw_of(p.orientation), tw.linear.x, tw.angular.z))
        elif name == 'pitch':
            rows[name].append((t, float(m.data)))
        elif name == 'gyro':
            rows[name].append((t, m.angular_velocity.z))
        elif name == 'slam':
            p = m.pose.pose
            rows[name].append((t, p.position.x, p.position.y, yaw_of(p.orientation)))
        elif name == 'fix':
            rows[name].append((t, m.latitude, m.longitude, float(m.status.status), float(m.position_covariance[0])))
        n += 1
        if n % 50000 == 0:
            print('  %d messages read' % n, flush=True)
    rows['time0'] = s0 if s0 is not None else (t0 or 0) * 1e-9      # the clock time that counts as 0 s
    return rows


def pack(rows):
    out = {}
    for name in ('scan', 'raw'):
        for k, v in pack_scans(rows.get(name, [])).items():
            out['%s_%s' % (name, k)] = v
    for name in ('local', 'map', 'wheels', 'gyro', 'slam', 'fix', 'pitch'):
        r = rows.get(name, [])
        out[name] = np.array(r, np.float64) if r else np.zeros((0, 0))
    out['time0'] = np.float64(rows.get('time0', 0.0))
    return out


def selftest():
    scans = [(0.0, -3.1, 0.014, [1.0, float('inf'), 2.5]), (0.1, -3.1, 0.014, [0.2, float('nan'), 70.0, 3.3333])]
    out = pack(dict(scan=scans, raw=[], local=[(0.0, 1.0, 2.0, 0.5, 0.3, 0.0)], wheels=[], gyro=[(0.0, 0.1), (0.01, 0.2)],
                    slam=[], fix=[]))
    assert out['scan_mm'].tolist() == [[1000, 0, 2500, 0], [200, 0, 65535, 3333]] and out['scan_count'].tolist() == [3, 4]
    assert out['raw_mm'].shape == (0, 0) and out['local'].shape == (1, 6) and out['gyro'].shape == (2, 2) and out['fix'].shape[0] == 0

    class Q:
        x = y = 0.0
        z, w = math.sin(0.4), math.cos(0.4)
    assert abs(yaw_of(Q) - 0.8) < 1e-9
    print('SELF-TEST PASS')
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('recording', nargs='?')
    ap.add_argument('--out', default='')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.recording:
        ap.error('give a recording, or --selftest')
    bag = os.path.abspath(a.recording.rstrip('/'))
    if not os.path.exists(os.path.join(bag, 'metadata.yaml')):
        sys.exit('No recording at %s (a folder made by ros2 bag record).' % bag)
    print('Reading the scans and the motion out of %s: about a minute.' % bag, flush=True)
    out = pack(read(bag))
    path = a.out or os.path.join(OUT_DIR, os.path.basename(bag) + '_scans.npz')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **out)
    print('\nSAVED %s  (%.1f MB)' % (path, os.path.getsize(path) / 1e6))
    print('  scans as SLAM gets them: %d, raw scans: %d' % (len(out['scan_t']), len(out['raw_t'])))
    print('  wheels + gyro positions: %d, wheels: %d, gyro readings: %d, SLAM positions: %d, GPS fixes: %d'
          % (len(out['local']), len(out['wheels']), len(out['gyro']), len(out['slam']), len(out['fix'])))
    return 0


if __name__ == '__main__':
    sys.exit(main())
