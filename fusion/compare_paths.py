#!/usr/bin/env python3
"""
compare_paths.py - WHEN during the drive do two replays start to disagree? No ROS needed.

Every replay logs the car's heading against the recording's own clock, so two runs
can be compared second by second. This prints each run's heading minus a reference
run's every 15 s, and the moment of the biggest sudden change. A difference that
appears in one step at one moment means a single bad match there; a slow drift
means the two setups disagree all the way along.

    python3 compare_paths.py                       # every run, against slam_tuned
    python3 compare_paths.py --ref slam_basic      # against another run
    python3 compare_paths.py slam_basic slam_ekf   # only these (plus the reference)

Also saves paths.png (all paths drawn over each other, start = dot) next to the runs.
"""
import csv
import math
import os
import sys

import numpy as np

ROOT = '/home/projects/replays'
COLOURS = [(40, 40, 220), (220, 120, 30), (40, 160, 40), (200, 40, 200), (30, 190, 220),
           (120, 120, 120), (20, 90, 160), (160, 60, 20)]


def load(folder):
    """-> (frame, t, x, y, yaw_rad unwrapped) or None."""
    rows = list(csv.DictReader(open(os.path.join(folder, 'trajectory.csv'))))
    for frame in ('map', 'odom'):
        pts = [(float(r[f'{frame}_t']), float(r[f'{frame}_x']), float(r[f'{frame}_y']),
                math.radians(float(r[f'{frame}_yaw_deg']))) for r in rows if r.get(f'{frame}_t')]
        if len(pts) >= 50:
            a = np.array(pts)
            order = np.argsort(a[:, 0], kind='stable')
            a = a[order]
            return frame, a[:, 0], a[:, 1], a[:, 2], np.unwrap(a[:, 3])
    return None


def heading_difference(ref, run, step=1.0):
    """-> (seconds from the start, run heading - reference heading in deg) on a common clock."""
    t0, t1 = max(ref[1][0], run[1][0]), min(ref[1][-1], run[1][-1])
    grid = np.arange(t0, t1, step)
    d = np.degrees(np.interp(grid, run[1], run[4]) - np.interp(grid, ref[1], ref[4]))
    d -= 360.0 * round(d[0] / 360.0)
    return grid - ref[1][0], d


def biggest_change(sec, diff, span=5):
    """Largest change of the difference within `span` seconds -> (size, start second)."""
    if len(diff) <= span:
        return 0.0, 0.0
    change = diff[span:] - diff[:-span]
    i = int(np.argmax(np.abs(change)))
    return float(change[i]), float(sec[i])


def draw(runs, path):
    try:
        import cv2
    except ImportError:
        return False
    allx = np.concatenate([r[2] for r in runs.values()])
    ally = np.concatenate([r[3] for r in runs.values()])
    span = max(allx.max() - allx.min(), ally.max() - ally.min(), 1.0)
    scale, pad, legend = 900.0 / span, 30, 24 * len(runs) + 10
    w = int((allx.max() - allx.min()) * scale) + 2 * pad
    h = int((ally.max() - ally.min()) * scale) + 2 * pad + legend
    img = np.full((h, max(w, 420), 3), 255, np.uint8)
    for i, (name, r) in enumerate(runs.items()):
        col = COLOURS[i % len(COLOURS)]
        px = ((r[2] - allx.min()) * scale + pad).astype(np.int32)
        py = (h - legend - pad - (r[3] - ally.min()) * scale).astype(np.int32)   # y up
        cv2.polylines(img, [np.column_stack([px, py]).reshape(-1, 1, 2)], False, col, 2)
        cv2.circle(img, (int(px[0]), int(py[0])), 7, col, -1)
        cv2.rectangle(img, (int(px[-1]) - 6, int(py[-1]) - 6), (int(px[-1]) + 6, int(py[-1]) + 6), col, 2)
        cv2.putText(img, name, (pad, h - legend + 22 * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    cv2.imwrite(path, img)
    return True


def main():
    args = sys.argv[1:]
    root, ref_name = ROOT, None
    for flag in ('--root', '--ref'):
        if flag in args:
            i = args.index(flag)
            if flag == '--root':
                root = args[i + 1]
            else:
                ref_name = args[i + 1]
            del args[i:i + 2]
    found = sorted(d for d in os.listdir(root)
                   if os.path.exists(os.path.join(root, d, 'trajectory.csv')))
    runs = {}
    for name in found:
        r = load(os.path.join(root, name))
        if r:
            runs[name] = r
    if not runs:
        sys.exit(f'No runs in {root}.')
    ref_name = ref_name or ('slam_tuned' if 'slam_tuned' in runs else next(iter(runs)))
    if ref_name not in runs:
        sys.exit(f'Reference run "{ref_name}" not found. Runs: {", ".join(runs)}')
    names = [n for n in (args or runs) if n in runs and n != ref_name]
    ref = runs[ref_name]
    diffs = {n: heading_difference(ref, runs[n]) for n in names}
    length = min(len(d[1]) for d in diffs.values())
    print(f'Heading of each run minus {ref_name}\'s (degrees), by time into the drive:\n')
    print(f'{"time":>6s} ' + ' '.join(f'{n[:14]:>14s}' for n in names))
    for i in range(0, length, 15):
        print(f'{diffs[names[0]][0][i]:5.0f}s ' + ' '.join(f'{diffs[n][1][i]:+14.0f}' for n in names))
    print(f'{"end":>6s} ' + ' '.join(f'{diffs[n][1][length - 1]:+14.0f}' for n in names))
    print('\nBiggest sudden change (within 5 s):')
    for n in names:
        size, when = biggest_change(*diffs[n])
        kind = 'one sudden step' if abs(size) > 0.5 * max(np.ptp(diffs[n][1]), 1e-6) and abs(size) > 20 \
            else 'no single big step: gradual, or several small ones'
        print(f'  {n:22s} {size:+6.0f} deg between {when:.0f} and {when + 5:.0f} s into the drive  ({kind})')
    out = os.path.join(root, 'paths.png')
    if draw({ref_name: ref, **{n: runs[n] for n in names}}, out):
        print(f'\nSaved {out}  (dot = start, square = end)')


if __name__ == '__main__':
    main()
