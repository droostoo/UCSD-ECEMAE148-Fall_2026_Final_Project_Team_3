#!/usr/bin/env python3
"""
fit_wheels.py - measure how wrong the wheel odometry is, using SLAM as the reference.

No ROS needed. It reads replay results (trajectory.csv), where every row has the
car's position from the wheels (odom) and from SLAM (map) at the same moment.
The drive is cut into 1-second pieces. For each piece it compares how far the
wheels say the car moved and turned with what SLAM says, then fits

    real turn     = yaw_rate_scale * wheel turn + yaw_trim_per_m * wheel distance
    real distance = speed_scale * wheel distance

  yaw_rate_scale   the wheels under- or over-count turns by this factor
  yaw_trim_per_m   the car curves this much (rad per metre) with the steering
                   centred: a steering-centre offset. + = pulls left
  speed_scale      the wheels under- or over-count distance by this factor

Pieces where SLAM jumped (a correction, not real motion) are left out automatically.

    python3 fit_wheels.py                        # uses slam_tuned and slam_ekf
    python3 fit_wheels.py slam_tuned slam_basic  # other reference runs

Prints the fit from each reference run (they should agree), how much it improves
the wheels-only path, and saves the average to /home/projects/replays/wheel_fit.yaml
for replay_all.py --wheel-fit. Nothing on the car changes.
"""
import csv
import math
import os
import sys

import numpy as np

ROOT = '/home/projects/replays'
WHEELBASE = 0.317
WINDOW = 10            # samples per piece (0.1 s each)


def load(path):
    """-> dict of arrays for rows that have both wheel and SLAM positions."""
    cols = {k: [] for k in ('ox', 'oy', 'oyaw', 'mx', 'my', 'myaw')}
    for r in csv.DictReader(open(path)):
        if r.get('odom_t') and r.get('map_t'):
            cols['ox'].append(float(r['odom_x'])); cols['oy'].append(float(r['odom_y']))
            cols['oyaw'].append(math.radians(float(r['odom_yaw_deg'])))
            cols['mx'].append(float(r['map_x'])); cols['my'].append(float(r['map_y']))
            cols['myaw'].append(math.radians(float(r['map_yaw_deg'])))
    d = {k: np.array(v) for k, v in cols.items()}
    d['oyaw'] = np.unwrap(d['oyaw']) if len(d['oyaw']) else d['oyaw']
    d['myaw'] = np.unwrap(d['myaw']) if len(d['myaw']) else d['myaw']
    return d


def steps(x, y, yaw):
    """Per-sample forward distance (signed, along the heading) and turn."""
    dx, dy = np.diff(x), np.diff(y)
    mid = yaw[:-1] + np.diff(yaw) / 2.0
    return dx * np.cos(mid) + dy * np.sin(mid), np.diff(yaw)


def windows(d, n=WINDOW):
    ds_w, dth_w = steps(d['ox'], d['oy'], d['oyaw'])
    ds_m, dth_m = steps(d['mx'], d['my'], d['myaw'])
    k = len(ds_w) // n
    cut = lambda a: a[:k * n].reshape(k, n).sum(axis=1)
    return cut(ds_w), cut(dth_w), cut(ds_m), cut(dth_m)


def fit(d):
    """-> dict with the three numbers, left/right scales and how many pieces were used."""
    ds_w, dth_w, ds_m, dth_m = windows(d)
    keep = np.abs(ds_w) > 0.03                         # the car was moving
    A = np.column_stack([dth_w, ds_w])
    for _ in range(4):                                 # fit, drop SLAM jumps, fit again
        sol, *_ = np.linalg.lstsq(A[keep], dth_m[keep], rcond=None)
        m = float(np.dot(ds_w[keep], ds_m[keep]) / np.dot(ds_w[keep], ds_w[keep]))
        r_yaw = dth_m - A @ sol
        r_dist = ds_m - m * ds_w
        s_yaw = 1.4826 * np.median(np.abs(r_yaw[keep])) + 1e-6
        s_dist = 1.4826 * np.median(np.abs(r_dist[keep])) + 1e-6
        keep = (np.abs(ds_w) > 0.03) & (np.abs(r_yaw) < 3.5 * s_yaw) & (np.abs(r_dist) < 3.5 * s_dist)
    out = {'yaw_rate_scale': float(sol[0]), 'yaw_trim_per_m': float(sol[1]), 'speed_scale': m,
           'pieces': int(keep.sum()), 'pieces_total': int((np.abs(ds_w) > 0.03).sum()),
           'yaw_noise_deg': float(math.degrees(s_yaw))}
    for name, side in (('left', dth_w > 0.03), ('right', dth_w < -0.03)):
        sel = keep & side
        if sel.sum() >= 8:
            out[name] = float(np.dot(dth_w[sel], dth_m[sel] - sol[1] * ds_w[sel])
                              / np.dot(dth_w[sel], dth_w[sel]))
            out[name + '_pieces'] = int(sel.sum())
    return out


def rebuild(d, k=1.0, c=0.0, m=1.0):
    """The wheels-only path again, with a correction applied. Starts at SLAM's start pose."""
    ds_w, dth_w = steps(d['ox'], d['oy'], d['oyaw'])
    yaw = d['myaw'][0] + np.concatenate([[0.0], np.cumsum(k * dth_w + c * ds_w)])
    mid = yaw[:-1] + np.diff(yaw) / 2.0
    x = d['mx'][0] + np.concatenate([[0.0], np.cumsum(m * ds_w * np.cos(mid))])
    y = d['my'][0] + np.concatenate([[0.0], np.cumsum(m * ds_w * np.sin(mid))])
    return x, y, yaw


def score(d, k=1.0, c=0.0, m=1.0):
    """How far the (corrected) wheels-only path is from SLAM's path."""
    x, y, yaw = rebuild(d, k, c, m)
    err = yaw - d['myaw']
    pos = np.hypot(x - d['mx'], y - d['my'])
    return {'yaw_rms': float(math.degrees(np.sqrt(np.mean(err ** 2)))),
            'yaw_end': float(math.degrees(err[-1])),
            'pos_mean': float(pos.mean()), 'pos_end': float(pos[-1])}


def main():
    args = sys.argv[1:]
    root = ROOT
    if '--root' in args:
        i = args.index('--root'); root = args[i + 1]; del args[i:i + 2]
    names = args or ['slam_tuned', 'slam_ekf']
    fits, data = [], {}
    print('Fit of the wheel odometry against SLAM (1 s pieces of the drive):\n')
    print(f'{"reference run":16s} {"turn scale":>10s} {"left":>6s} {"right":>6s} '
          f'{"pull":>13s} {"dist scale":>10s} {"pieces used":>12s}')
    for name in names:
        path = os.path.join(root, name, 'trajectory.csv')
        if not os.path.exists(path):
            print(f'{name:16s} no trajectory.csv, skipped')
            continue
        d = load(path)
        if len(d['ox']) < 300:
            print(f'{name:16s} too few positions, skipped')
            continue
        f = fit(d)
        fits.append(f); data[name] = d
        trim = math.degrees(math.atan(f['yaw_trim_per_m'] * WHEELBASE))
        side = 'left' if trim > 0 else 'right'
        print(f'{name:16s} {f["yaw_rate_scale"]:10.3f} {f.get("left", float("nan")):6.2f} '
              f'{f.get("right", float("nan")):6.2f} {abs(trim):5.2f} deg {side:5s} '
              f'{f["speed_scale"]:10.3f} {f["pieces"]:6d}/{f["pieces_total"]}')
    if not fits:
        sys.exit('No usable reference run. Run replay_all.py first.')
    avg = {k: float(np.mean([f[k] for f in fits]))
           for k in ('yaw_rate_scale', 'yaw_trim_per_m', 'speed_scale')}
    spread = max(f['yaw_rate_scale'] for f in fits) - min(f['yaw_rate_scale'] for f in fits)
    trim = math.degrees(math.atan(avg['yaw_trim_per_m'] * WHEELBASE))
    print(f'\nAverage: turns x{avg["yaw_rate_scale"]:.3f}, distance x{avg["speed_scale"]:.3f}, '
          f'steering centre off by {abs(trim):.2f} deg (pulls {"left" if trim > 0 else "right"}).')
    if len(fits) > 1:
        print(f'The reference runs differ by {spread:.3f} in turn scale'
              + (' - they agree.' if spread < 0.05 else ' - they do NOT agree well; treat with care.'))

    print('\nWheels-only path compared with SLAM over the whole drive:')
    print(f'{"reference run":16s} {"wheel model":22s} {"heading off (typical)":>21s} '
          f'{"at the end":>11s} {"position off (mean)":>20s} {"at the end":>11s}')
    models = [('as now', (1.0, 0.0, 1.0)),
              ('turns x1.15 only', (1.15, 0.0, 1.0)),
              ('fitted (all three)', (avg['yaw_rate_scale'], avg['yaw_trim_per_m'],
                                      avg['speed_scale']))]
    for name, d in data.items():
        for label, (k, c, m) in models:
            s = score(d, k, c, m)
            print(f'{name:16s} {label:22s} {s["yaw_rms"]:17.1f} deg {s["yaw_end"]:+8.1f} deg '
                  f'{s["pos_mean"]:18.2f} m {s["pos_end"]:9.2f} m')
    out = os.path.join(root, 'wheel_fit.yaml')
    with open(out, 'w') as f:
        for k, v in avg.items():
            f.write(f'{k}: {v:.5f}\n')
    print(f'\nSaved {out}. Nothing on the car has changed.')
    print('Note: SLAM starts from the wheels\' own guess, so it leans towards them. '
          'The real correction is probably a little larger than this fit.')


if __name__ == '__main__':
    main()
