#!/usr/bin/env python3
"""
fit_wheels_gps.py - calibrate the wheel odometry against GPS, using a whole drive.

    python3 fit_wheels_gps.py                               # outdoor_calib2 and outdoor_dec02 together
    python3 fit_wheels_gps.py BAG1 BAG2 ...                 # other recordings
    python3 fit_wheels_gps.py --apply                       # ... and write the result into config/fusion.yaml
    python3 fit_wheels_gps.py --gentle                      # only stretches with steering under 4 deg
    python3 fit_wheels_gps.py --gentle 6                    # ... under 6 deg

It reads the RAW wheel readings (/odom: speed and turn rate, before any correction)
and the GPS fixes (/fix), so it does not matter which wheel model the car was running.

Method. A wheel model turns raw speed and turn rate into corrected ones:
    speed     = distance * raw speed
    turn rate = (left or right factor + curve * tan(steering angle)^2) * raw turn rate
                + pull * raw speed
The drive is cut into overlapping stretches of 20 s and 60 s. For each stretch the wheels-only
path is laid over the GPS fixes as well as a rigid shift and rotation allows, and
what is left over is the error. The fit finds the numbers that make that error
smallest. GPS fixes arrive a little late; that delay is fitted too.

Honesty check. Each model is also fitted on one half of the drive and scored on the
other half. A term that only helps on the half it was fitted on is noise, not physics.

GPS fixes where the position stood still while the wheels turned are left out, and so is
the worst tenth of each stretch. A fit is only offered if its numbers are believable next
to the other measurements (indoor map, stand tests, straight-line GPS) and it beats the
car's current values on unseen driving.

Prints the table and saves <first recording>_wheelfit.png. Without --apply nothing changes.
"""
import math
import os
import sys

import numpy as np

WHEELBASE = 0.317
ERPM_GAIN, ERPM_OFFSET, STOPPED_ERPM = 4179.23, 256.33, 150.0
ANTENNA = (0.186, 0.050)          # GPS antenna ahead / left of the rear axle, m
WINDOWS = ((20.0, 5.0), (60.0, 10.0))   # (length, step) in s: short stretches and long ones
NAMES = ['distance', 'left', 'right', 'pull', 'curve', 'gps_delay']
RAW = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
SCALE = np.array([0.05, 0.05, 0.05, 0.01, 0.3, 0.2])      # sensible step for each number


def read_bag(bag):
    """-> (odom array [t, vx, wz], fix array [t, lat, lon]) with t in s from the start."""
    import yaml
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import NavSatFix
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
    reader.set_filter(rosbag2_py.StorageFilter(topics=['/odom', '/fix']))
    odom, fix, t0 = [], [], None
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        t0 = t_ns if t0 is None else t0
        t = (t_ns - t0) * 1e-9
        if topic == '/odom':
            m = deserialize_message(data, Odometry)
            odom.append((t, m.twist.twist.linear.x, m.twist.twist.angular.z))
        else:
            m = deserialize_message(data, NavSatFix)
            if m.status.status >= 0:
                fix.append((t, m.latitude, m.longitude))
    return np.array(odom), np.array(fix)


def prepare(odom, fix):
    """Raw arrays -> a dataset dict: wheel signals with standstill removed, GPS in metres."""
    t, v, w = odom[:, 0], odom[:, 1].copy(), odom[:, 2].copy()
    stopped = np.abs(ERPM_GAIN * v + ERPM_OFFSET) < STOPPED_ERPM
    v[stopped] = 0.0
    w[stopped] = 0.0
    lat0, lon0 = fix[0, 1], fix[0, 2]
    east = (fix[:, 2] - lon0) * 111320.0 * math.cos(math.radians(lat0))
    north = (fix[:, 1] - lat0) * 110540.0
    tan_d = np.where(np.abs(v) > 0.05, WHEELBASE * w / np.where(np.abs(v) > 0.05, v, 1.0), 0.0)
    dt = np.diff(t, prepend=t[0])
    wheel_dist = np.interp(fix[:, 0], t, np.cumsum(np.abs(v) * dt))
    gps_step = np.hypot(np.diff(east, prepend=east[0]), np.diff(north, prepend=north[0]))
    frozen = (np.diff(wheel_dist, prepend=wheel_dist[0]) > 0.3) & (gps_step < 0.03)
    return {'t': t, 'dt': dt, 'v': v, 'w': w, 'tan_d': tan_d, 'gt': fix[:, 0],
            'gxy': np.column_stack([east, north]), 'ok': ~frozen, 'wheel_dist': wheel_dist,
            'gps_step': gps_step}


def wheel_path(d, p):
    """Antenna position from the wheels alone under model p -> (t, xy)."""
    m, kl, kr, pull, curve, _ = p
    scale = np.where(d['w'] * d['v'] > 0, kl, kr) + curve * d['tan_d'] ** 2
    w = scale * d['w'] + pull * d['v']
    v = m * d['v']
    yaw = np.cumsum(w * d['dt'])
    x = np.cumsum(v * np.cos(yaw) * d['dt'])
    y = np.cumsum(v * np.sin(yaw) * d['dt'])
    c, s = np.cos(yaw), np.sin(yaw)
    return np.column_stack([x + c * ANTENNA[0] - s * ANTENNA[1], y + s * ANTENNA[0] + c * ANTENNA[1]])


MAX_STEER_DEG = [None]        # set by --gentle: only stretches with steering below this are used


def windows(d, lo=None, hi=None, kinds=WINDOWS):
    """Index ranges into the GPS fixes for each stretch (20 s and 60 s long) where the car moved.

    Long stretches let a small steady error (a steering pull, a few percent on turns)
    build up enough to be seen; short ones keep the fit from being all about drift.
    With --gentle, a stretch is skipped if the steering went past the limit in it: a GPS
    that reports once a second and smooths its positions cannot follow tight turns, and
    fitting to them drags every number the wrong way."""
    gt = d['gt']
    lo = gt[0] if lo is None else lo
    hi = gt[-1] if hi is None else hi
    dist = np.interp(gt, d['t'], np.cumsum(np.abs(d['v']) * d['dt']))
    limit = None if MAX_STEER_DEG[0] is None else math.tan(math.radians(MAX_STEER_DEG[0]))
    out = []
    for length, step in kinds:
        a = lo
        while a + length <= hi + 1e-6:
            i, j = np.searchsorted(gt, a), np.searchsorted(gt, a + length)
            if j - i >= 10 and dist[j - 1] - dist[i] > 10.0:
                sel = (d['t'] >= a) & (d['t'] < a + length) & (np.abs(d['v']) > 0.3)
                if limit is None or (sel.any() and np.percentile(np.abs(d['tan_d'][sel]), 90) <= limit):
                    out.append((i, j))
            a += step
    return out


def rigid_fit(src, dst):
    """Best shift + rotation of src onto dst -> squared distance of every point afterwards."""
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - cs, dst - cd
    h = a.T @ b
    ang = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
    r = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    return np.sum((a @ r.T - b) ** 2, axis=1)


def rigid_residual(src, dst, keep=0.9):
    """RMS distance between src and dst after the best shift + rotation of src.

    The worst tenth of the points is left out and the fit repeated, so a few bad GPS
    fixes cannot steer the result."""
    sq = rigid_fit(src, dst)
    if keep < 1.0 and len(sq) >= 10:
        good = sq <= np.quantile(sq, keep)
        sq = rigid_fit(src[good], dst[good])
    return math.sqrt(float(np.mean(sq)))


def score(sets, p):
    """Mean leftover error (m) over every stretch of every dataset. sets: [(d, windows)].
    Fixes where the GPS position stood still while the wheels turned are not used."""
    errs = []
    for d, wins in sets:
        xy = wheel_path(d, p)
        tq = d['gt'] - p[5]
        at_gps = np.column_stack([np.interp(tq, d['t'], xy[:, 0]), np.interp(tq, d['t'], xy[:, 1])])
        for i, j in wins:
            ok = d['ok'][i:j]
            if ok.sum() >= 8:
                errs.append(rigid_residual(at_gps[i:j][ok], d['gxy'][i:j][ok]))
    return float(np.mean(errs)) if errs else float('nan')


def nelder_mead(f, x0, iters=400):
    """Small Nelder-Mead minimiser (no scipy needed)."""
    n = len(x0)
    sim = np.vstack([x0] + [x0 + np.eye(n)[i] * 0.5 for i in range(n)])
    val = np.array([f(x) for x in sim])
    for _ in range(iters):
        order = np.argsort(val)
        sim, val = sim[order], val[order]
        if val[-1] - val[0] < 1e-5:
            break
        cen = sim[:-1].mean(axis=0)
        xr = cen + (cen - sim[-1])
        fr = f(xr)
        if fr < val[0]:
            xe = cen + 2 * (cen - sim[-1])
            fe = f(xe)
            sim[-1], val[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < val[-2]:
            sim[-1], val[-1] = xr, fr
        else:
            xc = cen + 0.5 * (sim[-1] - cen)
            fc = f(xc)
            if fc < val[-1]:
                sim[-1], val[-1] = xc, fc
            else:
                sim[1:] = sim[0] + 0.5 * (sim[1:] - sim[0])
                val[1:] = [f(x) for x in sim[1:]]
    return sim[np.argmin(val)]


def fit(sets, free, start=RAW):
    """Fit the numbers named in `free`, starting from `start`; the others stay put.

    sets: [(dataset, lo, hi)]. Two passes: first on the short stretches only, where the
    error surface is smooth, then on short and long together from that answer. Going
    straight to the long stretches can settle on a wrong combination of numbers."""
    idx = [NAMES.index(n) for n in free]
    start = np.array(start, dtype=float)
    short = [(d, windows(d, lo, hi, WINDOWS[:1])) for d, lo, hi in sets]
    both = [(d, windows(d, lo, hi)) for d, lo, hi in sets]

    def run(target, origin):
        def unpack(z):
            p = origin.copy()
            p[idx] = origin[idx] + z * SCALE[idx]
            p[5] = min(max(p[5], -0.5), 1.5)
            return p
        z = nelder_mead(lambda z: score(target, unpack(z)), np.zeros(len(idx)))
        return unpack(nelder_mead(lambda z: score(target, unpack(z)), z))
    return run(both, run(short, start))


def held_out(first, second, p_1, p_2):
    """Each half scored with the numbers fitted on the other half. None if a half has no stretches."""
    if not any(w for _, w in first) or not any(w for _, w in second):
        return None
    return (score(second, p_1) + score(first, p_2)) / 2


KNOWN_DISTANCE = 1.046     # straight-line GPS pieces (2 Dec) and the indoor fit against SLAM agree on this
HELD = np.array([KNOWN_DISTANCE, 1.0, 1.0, 0.0, 0.0, 0.0])
# GPS only saw gentle steering. For tight turns the only evidence is the indoor full-lock
# circles (303 deg counted for a taped 360; 644 for 730 by SLAM): a factor of about 1.13-1.19
# at 24 deg. A curve of 0.6 adds 0.12 at full lock and under 0.012 below 8 deg, so a gentle-turn
# factor near 1.03-1.07 from GPS and the full-lock tests can both hold.
KNOWN_CURVE = 0.6
HELD_C = np.array([KNOWN_DISTANCE, 1.0, 1.0, 0.0, KNOWN_CURVE, 0.0])
# (label, numbers to fit, starting point, family). Within a family each model starts from the one before.
MODELS = [
    ('A: distance, left, right',        ['distance', 'left', 'right', 'gps_delay'], RAW, 'A'),
    ('A: + steering pull',              ['distance', 'left', 'right', 'pull', 'gps_delay'], None, 'A'),
    (f'B: left, right (dist x{KNOWN_DISTANCE})', ['left', 'right', 'gps_delay'], HELD, 'B'),
    ('B: + steering pull',              ['left', 'right', 'pull', 'gps_delay'], None, 'B'),
    (f'C: as B, tight-turn curve {KNOWN_CURVE}', ['left', 'right', 'gps_delay'], HELD_C, 'C'),
    ('C: + steering pull',              ['left', 'right', 'pull', 'gps_delay'], None, 'C'),
]
PLAUSIBLE = {'distance': (0.97, 1.12), 'left': (0.90, 1.40), 'right': (0.90, 1.40)}
MAX_PULL_DEG = 1.5


def fit_chain(sets, label):
    """Fit the model called `label`, going through the simpler models of its family first."""
    family = [m for m in MODELS if m[3] == next(x[3] for x in MODELS if x[0] == label)]
    p = None
    for name, free, start, _ in family:
        p = fit(sets, free, start if start is not None else p)
        if name == label:
            return p
    return p


def cross_check(datasets, names, label, car_now):
    """Fit `label` on the other recording(s), then test on the one left out.

    -> (rows, no_worse, wins). no_worse: on every tested recording the new values drift no
    more than the car's current ones and leave no more error per stretch. wins: on how many
    they drift at least a quarter less."""
    rows, wins = [], 0
    for k, d in enumerate(datasets):
        train = [(x, None, None) for i, x in enumerate(datasets) if i != k]
        if sum(len(windows(x)) for x, _, _ in train) < 6 or len(windows(d)) < 4:
            continue
        turn = lambda sign: sum(float(np.sum(np.abs(x['w'] * x['dt'])[sign * x['w'] * x['v'] > 0])) for x, _, _ in train)
        if min(turn(1), turn(-1)) < 2 * math.pi:
            print(f'  ({names[k]} is not used as the test here: the other recording has under one full turn '
                  f'to one side, so left and right cannot both be fitted from it)')
            continue
        p_new = fit_chain(train, label)
        res = {}
        for tag, p in (('raw', RAW), ('car', car_now), ('new', p_new)):
            q = fit([(d, None, None)], ['gps_delay'], p)       # the GPS delay belongs to the drive, not the wheels
            res[tag] = (score([(d, windows(d))], q), float(np.median(drift(d, q)[0][d['ok']])), q)
        rows.append((names[k], res))
    no_worse, wins = bool(rows), 0
    for _, res in rows:
        if res['new'][1] > res['car'][1] * 1.02 or res['new'][0] > res['car'][0] * 1.03:
            no_worse = False
        if res['new'][1] <= res['car'][1] * 0.75:
            wins += 1
    return rows, no_worse, wins


def plausible(p):
    """A wheel model the other evidence allows (indoor mapping, stand tests, straight-line GPS)."""
    pull = abs(math.degrees(math.atan(p[3] * WHEELBASE)))
    return all(lo <= p[NAMES.index(k)] <= hi for k, (lo, hi) in PLAUSIBLE.items()) and pull <= MAX_PULL_DEG


def drift(d, p):
    """Wheels alone, lined up with GPS over the first 20 m, then left to run -> distances (m)."""
    xy = wheel_path(d, p)
    tq = d['gt'] - p[5]
    at_gps = np.column_stack([np.interp(tq, d['t'], xy[:, 0]), np.interp(tq, d['t'], xy[:, 1])])
    step = np.hypot(*np.diff(d['gxy'], axis=0).T)
    n = max(int(np.searchsorted(np.cumsum(step), 20.0)) + 2, 6)
    cs, cd = at_gps[:n].mean(axis=0), d['gxy'][:n].mean(axis=0)
    h = (at_gps[:n] - cs).T @ (d['gxy'][:n] - cd)
    ang = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
    r = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    moved = (xy - cs) @ r.T + cd
    return np.hypot(*(((at_gps - cs) @ r.T + cd) - d['gxy']).T), moved


def draw(path, d, tracks):
    try:
        import cv2
    except ImportError:
        return False
    pts = np.vstack([d['gxy']] + [t for _, _, t in tracks])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    scale, pad = 900.0 / max((hi - lo).max(), 1.0), 40
    size = ((hi - lo) * scale).astype(int) + 2 * pad
    img = np.full((size[1] + 40 + 24 * (len(tracks) + 1), max(size[0], 560), 3), 255, np.uint8)
    px = lambda xy: np.column_stack([(xy[:, 0] - lo[0]) * scale + pad,
                                     size[1] - pad - (xy[:, 1] - lo[1]) * scale]).astype(np.int32)
    for _, col, t in tracks:
        cv2.polylines(img, [px(t).reshape(-1, 1, 2)], False, col, 2)
    for q in px(d['gxy']):
        cv2.circle(img, (int(q[0]), int(q[1])), 3, (60, 60, 60), -1)
    cv2.line(img, (pad, size[1] + 14), (pad + int(10 * scale), size[1] + 14), (0, 0, 0), 2)
    cv2.putText(img, '10 m      dots = GPS fixes', (pad + int(10 * scale) + 8, size[1] + 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    for i, (label, col, _) in enumerate(tracks):
        cv2.putText(img, label, (pad, size[1] + 44 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    cv2.imwrite(path, img)
    return True


def frozen_report(datasets, names):
    for d, name in zip(datasets, names):
        bad = ~d['ok']
        if not bad.any():
            print(f'{name}: no fixes where the GPS stood still while the wheels turned.')
            continue
        idx = np.where(bad)[0]
        blocks = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
        longest = max(blocks, key=len)
        print(f'{name}: {bad.sum()} fixes where the GPS position stood still while the wheels turned, in '
              f'{len(blocks)} separate moments (longest {len(longest)} s, at {d["gt"][longest[0]]:.0f} s). They are left out.')


def analyse(datasets, car_now, png=None, names=None):
    names = names or [f'recording {i + 1}' for i in range(len(datasets))]
    full = [(d, windows(d)) for d in datasets]
    n_win = sum(len(w) for _, w in full)
    if n_win < 6:
        print(f'Only {n_win} usable stretches: too short a drive to fit.')
        return None
    whole = [(d, None, None) for d in datasets]
    mids = [(d['gt'][0] + d['gt'][-1]) / 2 for d in datasets]
    half1 = [(d, None, m) for d, m in zip(datasets, mids)]
    half2 = [(d, m, None) for d, m in zip(datasets, mids)]
    first = [(d, windows(d, hi=m)) for d, m in zip(datasets, mids)]
    second = [(d, windows(d, lo=m)) for d, m in zip(datasets, mids)]
    total = sum(float(np.sum(np.abs(d['v']) * d['dt'])) for d in datasets)
    left = sum(float(np.sum(np.abs(d['w'] * d['dt'])[d['w'] * d['v'] > 0])) for d in datasets)
    right = sum(float(np.sum(np.abs(d['w'] * d['dt'])[d['w'] * d['v'] < 0])) for d in datasets)
    print(f'Data: {total:.0f} m driven (by the raw wheels), {math.degrees(left):.0f} deg of left turning, '
          f'{math.degrees(right):.0f} deg of right turning, {n_win} stretches of 20 s and 60 s.')
    tight = max(float(np.percentile(np.abs(d['tan_d'][np.abs(d['v']) > 0.3]), 95)) for d in datasets)
    print(f'Tightest steering used (95% level): {math.degrees(math.atan(tight)):.0f} deg of the 24 deg available.')
    frozen_report(datasets, names)
    print()

    def unseen(p_1, p_2):
        return held_out(first, second, p_1, p_2)
    rows = []
    for label, start in (('raw wheels', RAW), ('on the car now', car_now)):
        # only the GPS delay is fitted for these two, so they are judged on the same terms as the fits
        p = (fit(whole, ['gps_delay'], start), fit(half1, ['gps_delay'], start), fit(half2, ['gps_delay'], start))
        rows.append((label, p[0], unseen(p[1], p[2])))
    last = {}
    for label, free, start, family in MODELS:
        print(f'  fitting {label.strip()} ...', flush=True)
        s0 = last.get(family, (start, start, start)) if start is None else (start, start, start)
        p = (fit(whole, free, s0[0]), fit(half1, free, s0[1]), fit(half2, free, s0[2]))
        last[family] = p
        rows.append((label, p[0], unseen(p[1], p[2])))
    med = lambda q: float(np.median(np.concatenate([drift(d, q)[0][d['ok']] for d in datasets])))
    print('\nLeftover error per stretch, and how far the wheels alone drift over the whole drive')
    print('(metres; GPS noise alone leaves roughly 0.3-0.5 m per stretch):')
    print(f'{"model":32s} {"all data":>9s} {"unseen half":>12s} {"drift":>7s}   distance   left  right    pull  curve  gps delay')
    for label, p, held in rows:
        h = f'{held:10.2f} m' if held is not None else '       n/a  '
        flag = '' if label.startswith(('raw', 'on the car')) or plausible(p) else '   <- not believable'
        print(f'{label:32s} {score(full, p):7.2f} m {h} {med(p):5.1f} m   x{p[0]:.3f}  x{p[1]:.3f} x{p[2]:.3f} '
              f'{math.degrees(math.atan(p[3] * WHEELBASE)):+5.2f}deg {p[4]:5.2f}   {p[5]:+.2f} s{flag}')
    print('\n"unseen half": fitted on one half of the driving, scored on the other. "drift": typical distance')
    print('from GPS when the wheels run alone for a whole drive. "pull": steering-centre offset (+ = left).')
    print(f'A fits the distance factor too. B holds it at x{KNOWN_DISTANCE}, the value straight-line GPS and the')
    print('indoor map agree on. C is B plus a fixed extra for tight turns, from the indoor full-lock circles')
    print(f'(curve {KNOWN_CURVE}: +{KNOWN_CURVE * math.tan(math.radians(24)) ** 2:.2f} at full lock, almost nothing at gentle angles). '
          '"not believable" = outside what the')
    print('other measurements allow.')

    now = rows[1]
    usable = [r for r in rows[2:] if plausible(r[1]) and r[2] is not None]
    if not usable:
        print('\nRESULT: no fitted model is believable. The car\'s values stay as they are.')
        return None
    best = min(r[2] for r in usable)
    near = [r for r in usable if r[2] <= best * 1.02]            # within 2% of the best counts as a tie
    chosen = ([r for r in near if r[0].startswith('C')] or near)[-1]   # prefer C: it also covers tight turns
    if 'pull' in chosen[0]:                                      # ... and the version without pull if it ties
        simpler = [r for r in near if r[0][0] == chosen[0][0] and 'pull' not in r[0]]
        chosen = simpler[0] if simpler else chosen
    by_unseen = now[2] is not None and chosen[2] <= now[2] * 0.95
    accept = by_unseen
    why = f'on unseen halves it leaves {chosen[2]:.2f} m per stretch against {now[2]:.2f} m now (needs 5% lower)'
    if len(datasets) > 1:
        print(f'\nCross-check of "{chosen[0].strip()}": fitted on the other recording, tested on the one left out.', flush=True)
        xrows, no_worse, wins = cross_check(datasets, names, chosen[0], car_now)
        print(f'{"tested on":22s} {"values":16s} {"error per stretch":>18s} {"drift":>8s}')
        for name, res in xrows:
            for tag, text in (('raw', 'raw wheels'), ('car', 'on the car now'), ('new', 'new fit')):
                print(f'{name:22s} {text:16s} {res[tag][0]:16.2f} m {res[tag][1]:6.1f} m')
        if not no_worse:
            print('Not passed: on a recording they were not fitted on, the new values do worse than the car\'s.')
            accept = False
            why = 'it does not hold up on a recording it was not fitted on'
        elif wins:
            print('Passed: no worse on any recording, and at least a quarter less drift on one.')
            accept = True
        else:
            print('Neutral: no worse, but not clearly better either.')
    if not accept:
        print(f'\nRESULT: the best believable fit ({chosen[0].strip()}) is not applied: {why}.')
        print('The car\'s values stay as they are.')
        return None
    p = chosen[1]
    print(f'\nRESULT: use "{chosen[0].strip()}". On unseen driving it leaves {chosen[2]:.2f} m per stretch; '
          f'the car\'s current values leave {now[2]:.2f} m.')
    print(f'    wheel_model_speed_scale: {p[0]:.3f}')
    print(f'    wheel_model_yaw_rate_scale_left: {p[1]:.3f}')
    print(f'    wheel_model_yaw_rate_scale_right: {p[2]:.3f}')
    print(f'    wheel_model_yaw_trim_per_m: {p[3]:.4f}')
    print(f'    wheel_model_yaw_rate_curve: {p[4]:.2f}')
    print(f'    (GPS fixes arrive about {p[5]:.2f} s late)')
    print(f'These come from gentle steering only (up to about {math.degrees(math.atan(tight)):.0f} deg). Tighter turns are not covered.')

    print('\nWheels alone over each whole drive, lined up with GPS over the first 20 m:')
    tracks = []
    for (label, q), col in zip((('raw wheels', rows[0][1]), ('on the car now', rows[1][1]), ('new fit', p)),
                               ((40, 140, 240), (160, 60, 160), (60, 160, 60))):
        for k, d in enumerate(datasets):
            dr, moved = drift(d, q)
            dr = dr[d['ok']]
            print(f'   {label:16s} {names[k]:22s} typically {np.median(dr):5.1f} m from the GPS, {dr[-1]:5.1f} m at the end, worst {dr.max():5.1f} m')
            if k == 0:
                tracks.append((label, col, moved))
    if png and draw(png, datasets[0], tracks):
        print(f'\nSaved {png}')
    return p


def apply_to_config(p, path):
    """Write the four wheel-model numbers into config/fusion.yaml (a backup is kept)."""
    import re
    import shutil
    text = open(path).read()
    new = {'wheel_model_speed_scale': f'{p[0]:.3f}', 'wheel_model_yaw_rate_scale_left': f'{p[1]:.3f}',
           'wheel_model_yaw_rate_scale_right': f'{p[2]:.3f}', 'wheel_model_yaw_trim_per_m': f'{p[3]:.4f}',
           'wheel_model_yaw_rate_curve': f'{p[4]:.2f}'}
    changes = []
    for key, val in new.items():
        m = re.search(rf'^(\s*{key}:\s*)([-+0-9.eE]+)', text, flags=re.M)
        if not m:
            print(f'APPLY FAILED: {key} not found in {path}. Nothing was changed.')
            return False
        changes.append((key, m.group(2), val))
        text = text[:m.start(2)] + val + text[m.end(2):]
    import datetime
    m = re.search(r'^(\s*)wheel_model_yaw_rate_scale_left:', text, flags=re.M)
    note = (f'{m.group(1)}# The five wheel_model values below were set by fit_wheels_gps.py --apply on '
            f'{datetime.date.today().isoformat()}\n{m.group(1)}# (best fit to GPS, gentle steering only). '
            f'The earlier values are in fusion.yaml.before_wheelfit.\n')
    text = text[:m.start()] + note + text[m.start():]
    shutil.copy(path, path + '.before_wheelfit')
    open(path, 'w').write(text)
    print(f'\nAPPLIED to {path} (the previous file is kept as fusion.yaml.before_wheelfit):')
    for key, old, val in changes:
        print(f'    {key}: {old} -> {val}')
    print('Restart godspeed.launch.py for it to take effect.')
    return True


DEFAULT_BAGS = ['/home/projects/bags/outdoor_calib2', '/home/projects/bags/outdoor_dec02']


def main():
    args = sys.argv[1:]
    apply = '--apply' in args
    if apply:
        args.remove('--apply')
    if '--gentle' in args:
        i = args.index('--gentle')
        deg = 4.0
        if i + 1 < len(args) and args[i + 1].replace('.', '', 1).isdigit():
            deg = float(args.pop(i + 1))
        args.pop(i)
        MAX_STEER_DEG[0] = deg
    bags = args or [b for b in DEFAULT_BAGS if os.path.isdir(b)]
    if not bags:
        sys.exit('No recording found. Give the folder(s) on the command line.')
    datasets, names = [], []
    for bag in bags:
        if not os.path.isdir(bag):
            sys.exit(f'Recording not found: {bag}')
        odom, fix = read_bag(bag)
        if len(odom) < 500 or len(fix) < 30:
            sys.exit(f'{bag}: not enough /odom or /fix data ({len(odom)} / {len(fix)} messages).')
        print(f'{bag}: {len(odom)} wheel readings, {len(fix)} GPS fixes')
        datasets.append(prepare(odom, fix))
        names.append(os.path.basename(bag.rstrip('/')))
    config = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'config', 'fusion.yaml')
    car_now = np.array([1.046, 1.018, 1.070, 0.0, 0.6, 0.0])
    try:
        import yaml
        y = yaml.safe_load(open(config))['fusion_helpers']['ros__parameters']
        car_now = np.array([y['wheel_model_speed_scale'], y['wheel_model_yaw_rate_scale_left'],
                            y['wheel_model_yaw_rate_scale_right'], y['wheel_model_yaw_trim_per_m'],
                            y.get('wheel_model_yaw_rate_curve', 0.0), 0.0])
    except Exception:
        pass
    p = analyse(datasets, car_now, bags[0].rstrip('/') + '_wheelfit.png', names)
    if apply and p is not None:
        apply_to_config(p, config)
    elif apply:
        print('\nNothing applied.')
    elif p is not None:
        print('\nTo put these numbers on the car, run the same command with --apply.')


if __name__ == '__main__':
    main()
