#!/usr/bin/env python3
"""
map_gps.py - tie a saved map to GPS coordinates, from a mapping drive's own GPS fixes.   (new in v70)

    python3 map_gps.py <map name> <recording>                 the map's first recording (its path.csv)
    python3 map_gps.py <map name> <recording> --path path_2.csv   a recording merged in with --with
    python3 map_gps.py <map name> --show                       what the map has now

e.g.   python3 /home/projects/final_project/fusion/map_gps.py plaza_all plaza5

Reads only /fix and /odometry/local from the recording (a minute or less), pairs every good fix with
where the corrected path (path.csv) says the car was at that moment, and keeps the pairs in
<map>/gps_pairs.npz and the fitted anchor in <map>/gps_anchor.json (see gps_anchor.py). Running it again
for the same recording replaces that recording's pairs; pairs gathered while driving (lidar_fit.py) stay.
Changes nothing else in the map folder. Run it in the container; it reads the recording, never writes it.
"""
import argparse
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gps_anchor  # noqa: E402

MAPS = '/home/projects/maps'
BAGS = '/home/projects/bags'


def read_path(path):
    rows = list(csv.DictReader(open(path)))
    return np.array([[float(r['t_s']), float(r['odom_x']), float(r['odom_y']), float(r['map_x']), float(r['map_y'])]
                     for r in rows])


def read_bag(bag):
    """-> (fixes (n, 4): t, lat, lon, status;  odometry (m, 3): t, x, y), times counted like scan_export.py's."""
    import rosbag2_py
    import yaml
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    with open(os.path.join(bag, 'metadata.yaml')) as f:
        meta = yaml.safe_load(f)['rosbag2_bagfile_information']
    have = {t['topic_metadata']['name']: t['topic_metadata']['type'] for t in meta['topics_with_message_count']
            if t['message_count']}
    topics = [t for t in ('/fix', '/odometry/local') if t in have]
    if '/fix' not in topics:
        sys.exit('The recording %s has no /fix: no GPS was recorded.' % bag)
    cls = {t: get_message(have[t]) for t in topics}
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id=meta.get('storage_identifier', 'mcap')),
                rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr'))
    reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
    fixes, odom, s0 = [], [], None
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        m = deserialize_message(data, cls[topic])
        s = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        s0 = s if s0 is None else s0
        if topic == '/fix':
            fixes.append((s - s0, m.latitude, m.longitude, float(m.status.status)))
        else:
            odom.append((s - s0, m.pose.pose.position.x, m.pose.pose.position.y))
    return np.array(fixes).reshape(-1, 4), np.array(odom).reshape(-1, 3)


def time_offset(path, odom, search=5.0, step=0.02):
    """The recording's clock here and path.csv's may start a fraction of a second apart: find the shift that
    lays this recording's wheels + gyro positions onto path.csv's odom columns. -> (seconds, metres left over)."""
    if len(odom) < 10:
        return 0.0, float('nan')
    best = (float('inf'), 0.0)
    t = path[:, 0]
    for dt in np.arange(-search, search + 1e-9, step):
        ok = (odom[:, 0] + dt >= t[0]) & (odom[:, 0] + dt <= t[-1])
        if ok.sum() < 10:
            continue
        x = np.interp(odom[ok, 0] + dt, t, path[:, 1])
        y = np.interp(odom[ok, 0] + dt, t, path[:, 2])
        miss = float(np.median(np.hypot(x - odom[ok, 1], y - odom[ok, 2])))
        best = min(best, (miss, float(dt)))
    return best[1], best[0]


def pair(fixes, path, dt=0.0):
    """Good fixes (status >= 0, finite) -> pairs (lat, lon, map x, map y) where path.csv covers that moment."""
    f = fixes[(fixes[:, 3] >= 0) & np.isfinite(fixes[:, 1]) & np.isfinite(fixes[:, 2])]
    t = f[:, 0] + dt
    f = f[(t >= path[0, 0]) & (t <= path[-1, 0])]
    t = f[:, 0] + dt
    return np.column_stack([f[:, 1], f[:, 2], np.interp(t, path[:, 0], path[:, 3]), np.interp(t, path[:, 0], path[:, 4])])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('name')
    ap.add_argument('recording', nargs='?')
    ap.add_argument('--path', default='path.csv')
    ap.add_argument('--show', action='store_true')
    ap.add_argument('--dir', default=MAPS)
    a = ap.parse_args(argv)
    folder = os.path.join(a.dir, a.name)
    if not os.path.exists(os.path.join(folder, 'layers.npz')):
        sys.exit('No saved map at %s' % folder)
    pairs, source = gps_anchor.load_pairs(folder)
    if a.show or not a.recording:
        kinds = {s: int((source == s).sum()) for s in sorted(set(source.tolist()))}
        print('%s: %d GPS pairs %s' % (a.name, len(pairs), kinds or ''))
        print(gps_anchor.describe(gps_anchor.load(folder)))
        return 0
    bag = a.recording.rstrip('/')
    if not os.path.exists(os.path.join(bag, 'metadata.yaml')):
        bag = os.path.join(BAGS, bag)
    if not os.path.exists(os.path.join(bag, 'metadata.yaml')):
        sys.exit('No recording at %s or %s' % (a.recording, bag))
    path_file = os.path.join(folder, a.path)
    if not os.path.exists(path_file):
        sys.exit('No %s in %s (map_make.py writes it; path_2.csv etc. for recordings merged in).' % (a.path, folder))
    path = read_path(path_file)
    print('Reading /fix and /odometry/local from %s ...' % bag, flush=True)
    fixes, odom = read_bag(bag)
    good = int(((fixes[:, 3] >= 0) & np.isfinite(fixes[:, 1])).sum()) if len(fixes) else 0
    print('  %d GPS fixes, %d with a position' % (len(fixes), good))
    dt, miss = time_offset(path, odom)
    print('  clocks lined up: shift %.2f s (wheels + gyro then %.3f m apart)' % (dt, miss))
    new = pair(fixes, path, dt)
    label = 'rec:' + os.path.basename(bag)[:12]
    keep = source != label
    pairs, source = np.vstack([pairs[keep], new]), np.concatenate([source[keep], np.full(len(new), label)])
    anchor = gps_anchor.save(folder, pairs, source)
    print('  %d pairs from this recording; %d in all' % (len(new), len(pairs)))
    print(gps_anchor.describe(anchor))
    if anchor is None:
        print('  Not enough good fixes spread over the map yet (needs %d over %.0f m). Driving on the saved map with '
              'GPS will add more.' % (gps_anchor.MIN_PAIRS, gps_anchor.MIN_SPREAD))
    elif anchor['typical_miss'] > 8.0:
        print('  WARNING: GPS misses by %.0f m typically here; the search circle will be wide.' % anchor['typical_miss'])
    print('Saved in %s (gps_pairs.npz, gps_anchor.json)' % folder)
    return 0


if __name__ == '__main__':
    sys.exit(main())
