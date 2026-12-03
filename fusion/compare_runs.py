#!/usr/bin/env python3
"""
compare_runs.py - put the replay results side by side. No ROS needed.

    python3 compare_runs.py                      # every run in /home/projects/replays
    python3 compare_runs.py slam_basic slam_ekf  # only these

For each run (a folder made by replay.launch.py name:=...):
  end error   how far the last position is from the first, and the heading difference.
              The drive ended roughly where it began, facing the same way, so the
              right answer is about 0 m and 0 deg. "Roughly": differences under
              ~0.2 m / ~5 deg between runs are within how exactly the car was parked.
  path        distance driven according to that setup
  jumps       corrections: moments when the position steps further than the car's speed
              can explain (more than 5 cm). Steps within 1 s of each other count as one.
              "biggest" is the largest single step. Fewer and smaller = smoother
  occupied    wall cells in the final map. For the same flat, fewer = thinner walls
              with less doubling
Also writes comparison.csv next to the run folders.
"""
import csv
import math
import os
import sys

ROOT = '/home/projects/replays'
JUMP_M = 0.05          # a step this much larger than speed x time counts as a jump
MAX_SPEED = 1.5        # m/s, generous for an indoor drive


def read_run(folder):
    """-> (frame used, [(t, x, y, yaw_deg), ...]) from trajectory.csv."""
    rows = list(csv.DictReader(open(os.path.join(folder, 'trajectory.csv'))))
    for frame in ('map', 'odom'):
        pts = [(float(r[f'{frame}_t']), float(r[f'{frame}_x']), float(r[f'{frame}_y']),
                float(r[f'{frame}_yaw_deg'])) for r in rows if r.get(f'{frame}_t')]
        if len(pts) >= 2:
            return frame, pts
    return None, []


def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def metrics(pts):
    (t0, x0, y0, yaw0), (t1, x1, y1, yaw1) = pts[0], pts[-1]
    path, jumps, biggest, turned, last_jump = 0.0, 0, 0.0, 0.0, -1e9
    for (ta, xa, ya, wa), (tb, xb, yb, wb) in zip(pts, pts[1:]):
        step = math.hypot(xb - xa, yb - ya)
        path += step
        turned += wrap(wb - wa)
        excess = step - MAX_SPEED * max(tb - ta, 0.0)
        if excess > JUMP_M:
            if tb - last_jump > 1.0:
                jumps += 1
            last_jump = tb
            biggest = max(biggest, step)
    return {'duration_s': t1 - t0, 'end_dist_m': math.hypot(x1 - x0, y1 - y0),
            'end_yaw_deg': wrap(yaw1 - yaw0), 'path_m': path, 'turned_deg': turned,
            'jumps': jumps, 'biggest_jump_m': biggest}


def wheel_model(s):
    """Short label for the wheel correction a run used."""
    k = float(s.get('yaw_rate_scale', 1.0) or 1.0)
    c = float(s.get('yaw_trim_per_m', 0.0) or 0.0)
    m = float(s.get('speed_scale', 1.0) or 1.0)
    if (k, c, m) == (1.0, 0.0, 1.0):
        # no explicit numbers: the measured wheel model from config/fusion.yaml, or nothing
        return 'model' if s.get('wheel_model') == 'true' else 'raw'
    if (c, m) == (0.0, 1.0):
        return f'x{k:g}'
    return 'fit'


def read_kv(path):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            if ':' in line:
                k, v = line.split(':', 1)
                out[k.strip()] = v.strip()
    return out


def main():
    root = ROOT
    args = [a for a in sys.argv[1:]]
    if '--root' in args:
        i = args.index('--root')
        root = args[i + 1]
        del args[i:i + 2]
    names = args or sorted(d for d in os.listdir(root)
                           if os.path.exists(os.path.join(root, d, 'trajectory.csv')))
    if not names:
        sys.exit(f'No runs found in {root}. Run replay.launch.py first.')
    results = []
    for name in names:
        folder = os.path.join(root, name)
        frame, pts = read_run(folder)
        if not pts:
            print(f'{name}: no positions recorded, skipped')
            continue
        m = metrics(pts)
        s = read_kv(os.path.join(folder, 'settings.txt'))
        ms = read_kv(os.path.join(folder, 'map_stats.txt'))
        m.update(name=name, frame=frame, setup=s.get('setup', '?'),
                 profile=s.get('slam_profile', '?'), floor=s.get('floor_filter', '?'),
                 yaw_scale=wheel_model(s), occupied=ms.get('occupied', '-'),
                 gyro={'true': 'yes', 'false': 'no'}.get(s.get('imu', 'false' if s else '?'), '?'))
        results.append(m)
    head = (f'{"run":22s} {"setup":9s} {"slam":8s} {"floor":5s} {"wheels":6s} {"gyro":4s} {"frame":5s} '
            f'{"end error":>17s} {"path":>7s} {"jumps":>5s} {"biggest":>8s} {"occupied":>8s}')
    print(head)
    print('-' * len(head))
    for m in results:
        end = f'{m["end_dist_m"]:.2f} m {m["end_yaw_deg"]:+6.1f} deg'
        print(f'{m["name"]:22s} {m["setup"]:9s} {m["profile"]:8s} {m["floor"]:5s} '
              f'{m["yaw_scale"]:6s} {m["gyro"]:4s} {m["frame"]:5s} {end:>17s} {m["path_m"]:6.1f}m '
              f'{m["jumps"]:5d} {m["biggest_jump_m"]:7.2f}m {m["occupied"]:>8s}')
    groups = {}
    for m in results:
        groups.setdefault((m['setup'], m['profile'], m['floor'], m['yaw_scale'], m['gyro']), []).append(m)
    if any(len(g) > 1 for g in groups.values()):
        print('\nSame setup run more than once (a wide spread means the result is partly chance):')
        print(f'{"setup":9s} {"slam":8s} {"floor":5s} {"wheels":6s} {"gyro":4s} {"runs":>4s}  '
              f'{"end heading, each run (deg)":34s} {"end distance, each run (m)"}')
        for (setup, prof, floor, wheels, gyro), g in groups.items():
            if len(g) > 1:
                yaws = ' '.join(f'{m["end_yaw_deg"]:+.0f}' for m in g)
                dists = ' '.join(f'{m["end_dist_m"]:.2f}' for m in g)
                print(f'{setup:9s} {prof:8s} {floor:5s} {wheels:6s} {gyro:4s} {len(g):4d}  {yaws:34s} {dists}')
    out = os.path.join(root, 'comparison.csv')
    cols = ['name', 'setup', 'profile', 'floor', 'yaw_scale', 'frame', 'duration_s', 'end_dist_m',
            'end_yaw_deg', 'path_m', 'turned_deg', 'jumps', 'biggest_jump_m', 'occupied']
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for m in results:
            w.writerow({c: (f'{m[c]:.3f}' if isinstance(m[c], float) else m[c]) for c in cols})
    print(f'\nSaved {out}')
    print('The car was parked roughly on its start: treat end errors within ~0.2 m / ~5 deg '
          'of each other as equal.')


if __name__ == '__main__':
    main()
