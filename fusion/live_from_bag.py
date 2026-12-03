#!/usr/bin/env python3
"""
live_from_bag.py - what the car itself worked out during the recorded drive.

The recording holds the live /tf (map -> odom from slam_toolbox, odom -> base_link
from the wheel filter) and the live /map. This reads them straight from the file,
with nothing replayed, and writes them in the same form as a replay:
    /home/projects/replays/live/trajectory.csv, map.png, map_stats.txt, settings.txt
so compare_runs.py can show the real drive next to the replays.

    python3 live_from_bag.py [--bag DIR] [--root DIR]
"""
import argparse
import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
COLUMNS = ['wall_s', 'odom_t', 'odom_x', 'odom_y', 'odom_yaw_deg',
           'map_t', 'map_x', 'map_y', 'map_yaw_deg']


def rows_from_tf(events, step=0.1):
    """events: (t, parent, child, x, y, yaw_rad) in time order -> CSV rows.

    Keeps the newest odom->base_link and map->odom, and every `step` seconds writes
    the car's position in odom and (once map->odom exists) in map."""
    ob = mo = None
    t0 = next_t = None
    rows = []
    for t, parent, child, x, y, yaw in events:
        if (parent, child) == ('odom', 'base_link'):
            ob = (x, y, yaw)
        elif (parent, child) == ('map', 'odom'):
            mo = (x, y, yaw)
            continue
        else:
            continue
        if t0 is None:
            t0 = next_t = t
        if t < next_t:
            continue
        next_t = t + step
        row = [f'{t - t0:.2f}', f'{t:.3f}', f'{ob[0]:.4f}', f'{ob[1]:.4f}',
               f'{math.degrees(ob[2]):.2f}']
        if mo is not None:
            c, s = math.cos(mo[2]), math.sin(mo[2])
            yaw_m = math.atan2(math.sin(mo[2] + ob[2]), math.cos(mo[2] + ob[2]))
            row += [f'{t:.3f}', f'{mo[0] + c * ob[0] - s * ob[1]:.4f}',
                    f'{mo[1] + s * ob[0] + c * ob[1]:.4f}', f'{math.degrees(yaw_m):.2f}']
        else:
            row += ['', '', '', '']
        rows.append(row)
    return rows


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', default='/home/projects/bags/apartment_dec02')
    ap.add_argument('--root', default='/home/projects/replays')
    a = ap.parse_args()

    import yaml
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from tf2_msgs.msg import TFMessage
    from nav_msgs.msg import OccupancyGrid

    storage = 'mcap'
    try:
        with open(os.path.join(a.bag, 'metadata.yaml')) as f:
            storage = yaml.safe_load(f)['rosbag2_bagfile_information']['storage_identifier']
    except Exception:
        pass
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=a.bag, storage_id=storage),
                rosbag2_py.ConverterOptions(input_serialization_format='cdr',
                                            output_serialization_format='cdr'))
    reader.set_filter(rosbag2_py.StorageFilter(topics=['/tf', '/map']))

    events, last_map = [], None
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        if topic == '/tf':
            for tr in deserialize_message(data, TFMessage).transforms:
                events.append((t_ns * 1e-9, tr.header.frame_id.lstrip('/'),
                               tr.child_frame_id.lstrip('/'), tr.transform.translation.x,
                               tr.transform.translation.y, yaw_of(tr.transform.rotation)))
        elif topic == '/map':
            last_map = data
    rows = rows_from_tf(events)
    out = os.path.join(a.root, 'live')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'trajectory.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)
    with open(os.path.join(out, 'settings.txt'), 'w') as f:
        f.write('setup: live\nslam_profile: default\nfloor_filter: true\nyaw_rate_scale: 1.0\n'
                f'name: live\nbag: {a.bag}\n')
    if last_map is not None:
        sys.path.insert(0, HERE)
        import cv2
        from save_map import grid_to_image, map_stats
        m = deserialize_message(last_map, OccupancyGrid)
        cv2.imwrite(os.path.join(out, 'map.png'),
                    grid_to_image(m.data, m.info.width, m.info.height, 4))
        with open(os.path.join(out, 'map_stats.txt'), 'w') as f:
            for k, v in dict(map_stats(m.data), resolution=m.info.resolution).items():
                f.write(f'{k}: {v}\n')
    print(f'live: {len(rows)} positions from {len(events)} transforms -> {out}')


if __name__ == '__main__':
    main()
