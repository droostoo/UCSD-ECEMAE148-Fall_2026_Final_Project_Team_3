#!/usr/bin/env python3
"""
gps_check.py - try the GPS hand-over logic WITHOUT driving: on made-up drives and on recordings.

    python3 gps_check.py                                         # the made-up drives (no ROS, no car)
    python3 gps_check.py /home/projects/bags/outdoor_imu1 /home/projects/bags/outdoor_imu3
    python3 gps_check.py --q 0.01 <recording>                    # same, with a calmer filter (see below)

What it runs
  The decisions of gps_to_map (is this fix usable, how uncertain is it, pass it on or not) in
  two versions side by side: OLD = as v36 decided on 3 Dec, NEW = with the path-shape test,
  the measured uncertainty and no fixes while standing.
  Behind them a SMALL STAND-IN for the map filter (ekf_map): it keeps the car's position on
  the map from the local filter's motion, SLAM positions and whatever GPS is passed on, with
  the same growth of doubt between measurements as robot_localization's default (--q, m2/s).
  It is not the car's filter, but it reacts the same way to a bad fix: the less SLAM has said
  lately and the more certain the fix claims to be, the further it gets pulled.

Made-up drives (the truth is known, so errors can be measured)
  open         good GPS in the open, LiDAR sees nothing useful
  building     good GPS -> into a building (bouncing signal, then none) -> out again
  bouncing     a building where the receiver keeps a "fix" that jumps around
  wandering    GPS that looks steady but slides away sideways for a minute
  frozen       the position stops updating for 20 s while the car drives
  slow         walking pace with a receiver that smooths its output
Each prints what should happen and PASS or FAIL for the NEW logic.

Recordings (no truth, so it reports behaviour)
  how much GPS was used, how uncertain it was said to be against how far it really was from
  the filter, and how often and how far the position was pulled in one go.
Needs /fix, /odometry/local and /slam/pose in the recording. Changes nothing.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    import gps_to_map_new as g2m          # a candidate copy, if one has been put next to this script
except ImportError:
    import gps_to_map as g2m
if 'legacy' not in g2m.GpsToMap.__init__.__code__.co_varnames:
    sys.exit('The gps_to_map.py next to this script is older than v37: deploy v37, or copy gps_to_map_new.py here.')

LAT0, LON0 = 32.8812, -117.2335
EAST, NORTH = g2m.enu_factors(LAT0)
JUMP = 0.5            # m: a pull this large in one go counts as a jump


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


class MiniFilter:
    """Stand-in for ekf_map: the turn and shift that lay the local filter's frame onto the map."""

    def __init__(self, q_xy=0.05, q_yaw=0.06):
        self.q_xy, self.q_yaw = q_xy, q_yaw
        self.cyaw, self.c = 0.0, np.zeros(2)
        self.var, self.vyaw = 1.0, 0.3

    def pose(self, local):
        xy = rot(self.cyaw) @ local[:2] + self.c
        return xy, local[2] + self.cyaw

    def wait(self, dt):
        self.var += self.q_xy * dt
        self.vyaw += self.q_yaw * dt

    def position(self, z, std, local):
        xy, _ = self.pose(local)
        k = self.var / (self.var + std ** 2)
        pull = k * (np.asarray(z) - xy)
        self.c = self.c + pull
        self.var *= 1.0 - k
        return float(np.hypot(*pull))

    def heading(self, yaw, std, local):
        xy, now = self.pose(local)
        k = self.vyaw / (self.vyaw + std ** 2)
        self.cyaw += k * wrap(yaw - now)
        self.c = xy - rot(self.cyaw) @ local[:2]          # the car stays where it is, only its heading changes
        self.vyaw *= 1.0 - k


def ease_slam(slam, settle_s=3.0):
    """What slam_pose_relay does since v37: after open ground, SLAM's uncertainty comes down
    over settle_s instead of at once (same rule as slam_pose_relay.eased)."""
    out, back = slam.copy(), None
    for i in range(1, len(out)):
        if slam[i - 1, 4] > 1.0 and slam[i, 4] <= 1.0:
            back = (slam[i, 0], slam[i - 1, 4], slam[i - 1, 5])
        if back and slam[i, 4] <= 1.0:
            since = slam[i, 0] - back[0]
            if since < settle_s:
                f = 1.0 - since / settle_s
                out[i, 4] = slam[i, 4] * (back[1] / slam[i, 4]) ** f
                out[i, 5] = slam[i, 5] * (back[2] / slam[i, 5]) ** f
            else:
                back = None
    return out


def run(d, legacy, q=0.05, settings=None):
    """One pass over a drive. d: 'local' (t,x,y,yaw,v), 'slam' (t,x,y,yaw,std_xy,std_yaw),
    'fix' (t,lat,lon,has_fix), optional 'truth' (t,x,y). -> dict of results."""
    logic = g2m.GpsToMap(legacy=legacy, **(settings or {}))
    filt = MiniFilter(q_xy=q)
    loc = d['local']
    lyaw = np.unwrap(loc[:, 3])
    local_at = lambda t: np.array([np.interp(t, loc[:, 0], loc[:, 1]), np.interp(t, loc[:, 0], loc[:, 2]),
                                   np.interp(t, loc[:, 0], lyaw)])
    speed_at = lambda t: float(np.interp(t, loc[:, 0], loc[:, 4]))
    slam = d['slam'] if legacy else ease_slam(d['slam'])
    events = sorted([(r[0], 0, i) for i, r in enumerate(slam)] + [(r[0], 1, i) for i, r in enumerate(d['fix'])])
    out = {'states': [], 'passed': [], 'pulls': [], 'path': [], 'timeline': []}
    last_t, started, said = None, False, None
    for t, kind, i in events:
        if t < loc[0, 0] or t > loc[-1, 0]:
            continue
        local = local_at(t)
        if last_t is not None:
            filt.wait(t - last_t)
        last_t = t
        if kind == 0:
            _, x, y, yaw, sxy, syaw = slam[i]
            if not started:                                # the first SLAM position places the map
                filt.cyaw = yaw - local[2]
                filt.c = np.array([x, y]) - rot(filt.cyaw) @ local[:2]
                filt.var, filt.vyaw, started = sxy ** 2, syaw ** 2, True
            else:
                pull = filt.position((x, y), sxy, local)
                filt.heading(yaw, syaw, local)
                out['pulls'].append((t, pull, 'SLAM'))
        else:
            _, lat, lon, has_fix = d['fix'][i]
            xy, yaw = filt.pose(local)
            res = logic.on_fix(t, lat, lon, bool(has_fix), (local[0], local[1]), (xy[0], xy[1], yaw, speed_at(t)))
            logic.check_timeout(t)
            out['states'].append((t, logic.state, res is not None))
            if logic.state != said:
                said = logic.state
                out['timeline'].append((t, 'GPS %s: %s' % (logic.state, logic.reason)))
            if res is not None:
                gap = math.hypot(res[0] - xy[0], res[1] - xy[1])
                pull = filt.position(res[:2], res[2], local)
                out['passed'].append((t, res[0], res[1], res[2], gap))
                out['pulls'].append((t, pull, 'GPS'))
        xy, _ = filt.pose(local)
        out['path'].append((t, xy[0], xy[1]))
    out['path'] = np.array(out['path']).reshape(-1, 3)
    out['passed'] = np.array(out['passed']).reshape(-1, 5)
    return out


def summary(d, r):
    """Numbers for one pass."""
    fixes = [s for s in r['states']]
    with_fix = max(1, len(fixes))
    s = {'used': 100.0 * sum(1 for _, _, p in fixes if p) / with_fix,
         'in_use': 100.0 * sum(1 for _, st, _ in fixes if st == 'IN USE') / with_fix,
         'poor': 100.0 * sum(1 for _, st, _ in fixes if st in ('POOR', 'NO FIX')) / with_fix}
    for who in ('GPS', 'SLAM'):
        pulls = [p for _, p, w in r['pulls'] if w == who]
        s['jumps_' + who] = sum(1 for p in pulls if p > JUMP)
        s['max_' + who] = max(pulls) if pulls else 0.0
    if len(r['passed']):
        s['said'] = float(np.median(r['passed'][:, 3]))
        s['gap'] = float(np.median(r['passed'][:, 4]))
        s['gap95'] = float(np.percentile(r['passed'][:, 4], 95))
    if 'truth' in d and len(r['path']):
        tr = d['truth']
        err = np.hypot(r['path'][:, 1] - np.interp(r['path'][:, 0], tr[:, 0], tr[:, 1]),
                       r['path'][:, 2] - np.interp(r['path'][:, 0], tr[:, 0], tr[:, 2]))
        s['err'], s['err_max'] = float(np.median(err)), float(err.max())
        if len(r['passed']):
            pe = np.hypot(r['passed'][:, 1] - np.interp(r['passed'][:, 0], tr[:, 0], tr[:, 1]),
                          r['passed'][:, 2] - np.interp(r['passed'][:, 0], tr[:, 0], tr[:, 2]))
            s['bad_passed'] = int((pe > 3.0).sum())
            s['real'] = float(np.median(pe))
        else:
            s['bad_passed'] = 0
    return s


def show(name, d, results):
    print('\n%s' % name)
    print('  %-34s %12s %12s' % ('', 'OLD (v36)', 'NEW'))
    rows = [('fixes passed to the filter', 'used', '%.0f%%'), ('time GPS was POOR / NO FIX', 'poor', '%.0f%%'),
            ('uncertainty given (typical)', 'said', '%.2f m'), ('really that far from the truth', 'real', '%.2f m'),
            ('distance GPS <-> filter (typical)', 'gap', '%.2f m'), ('distance GPS <-> filter (95%)', 'gap95', '%.2f m'),
            ('fixes passed that were 3 m+ wrong', 'bad_passed', '%d'),
            ('pulls over %.1f m caused by GPS' % JUMP, 'jumps_GPS', '%d'), ('biggest pull by GPS', 'max_GPS', '%.2f m'),
            ('pulls over %.1f m caused by SLAM' % JUMP, 'jumps_SLAM', '%d'), ('biggest pull by SLAM', 'max_SLAM', '%.2f m'),
            ('filter error (typical)', 'err', '%.2f m'), ('filter error (worst)', 'err_max', '%.2f m')]
    for label, key, fmt in rows:
        if any(key in s for s in results):
            print('  %-34s %12s %12s' % (label, *[(fmt % s[key]) if key in s else '-' for s in results]))


# ---------------------------------------------------------------- made-up drives
def make(seed, legs, gps, slam, drift=0.0004, lag=0.3):
    """legs: [(seconds, speed, curvature)], gps(t) -> mode, slam(t) -> 'trusted' | 'open' | None."""
    rng = np.random.default_rng(seed)
    dt = 0.05
    v_cmd = np.concatenate([np.full(int(s / dt), v) for s, v, _ in legs])
    k_cmd = np.concatenate([np.full(int(s / dt), k) for s, _, k in legs])
    n = len(v_cmd)
    t = np.arange(n) * dt
    v = np.zeros(n)
    for i in range(1, n):
        v[i] = v[i - 1] + np.clip(v_cmd[i] - v[i - 1], -2 * dt, 2 * dt)
    wz = v * k_cmd
    yaw = 0.4 + np.cumsum(wz) * dt
    x, y = np.cumsum(v * np.cos(yaw)) * dt, np.cumsum(v * np.sin(yaw)) * dt
    ly = np.cumsum(wz * 1.003 + drift) * dt                # local filter: slightly wrong turn rate -> drifts slowly
    lx, lyy = np.cumsum(v * np.cos(ly)) * dt, np.cumsum(v * np.sin(ly)) * dt
    d = {'truth': np.column_stack([t, x, y]), 'local': np.column_stack([t, lx, lyy, ly, v])}
    rows = []
    for i in range(0, n, 7):                               # SLAM about 3 times a second while moving
        mode = slam(t[i])
        if mode and v[i] > 0.05:
            sxy, syaw = (0.05, math.radians(2)) if mode == 'trusted' else (3.0, math.radians(30))
            noise = 0.02 if mode == 'trusted' else 0.8
            rows.append((t[i], x[i] + rng.normal(0, noise), y[i] + rng.normal(0, noise),
                         yaw[i] + rng.normal(0, 0.01 if mode == 'trusted' else 0.2), sxy, syaw))
    d['slam'] = np.array(rows).reshape(-1, 6)
    turn, shift = math.radians(37.0), np.array([12.0, -7.0])
    fixes, held, walk, slide, smooth = [], None, np.zeros(2), 0.0, None
    for i in range(int(1 / dt), n, int(1 / dt)):
        j = max(i - int(lag / dt), 0)
        ant = np.array([x[j] + 0.186 * math.cos(yaw[j]) - 0.05 * math.sin(yaw[j]),
                        y[j] + 0.186 * math.sin(yaw[j]) + 0.05 * math.cos(yaw[j])])
        mode = gps(t[i])
        wave = 0.4 * np.array([math.sin(t[i] / 25.0), math.cos(t[i] / 31.0)])
        smooth = ant.copy() if smooth is None else smooth + (ant - smooth) / 6.0
        if mode == 'none':
            fixes.append((t[i], float('nan'), float('nan'), 0))
            continue
        if mode == 'bounce':
            walk = np.clip(walk + rng.normal(0, 2.5, 2), -15, 15)
            p = ant + walk
        elif mode == 'wander':
            slide += 0.3
            p = ant + wave + slide * np.array([-math.sin(yaw[j]), math.cos(yaw[j])]) + rng.normal(0, 0.15, 2)
        elif mode == 'frozen' and held is not None:
            p = held
        elif mode == 'smooth':
            p = smooth + rng.normal(0, 0.08, 2)
        else:
            walk, slide = np.zeros(2), 0.0
            p = ant + wave + rng.normal(0, 0.25, 2)
        held = p
        en = rot(-turn) @ (p - shift)                      # map = turn * east/north + shift
        fixes.append((t[i], LAT0 + en[1] / NORTH, LON0 + en[0] / EAST, 1))
    d['fix'] = np.array(fixes).reshape(-1, 4)
    return d


LOOPS = [(8, 0, 0)] + [(14, 2.0, 0.0), (9, 1.5, 0.22), (12, 2.0, 0.0), (9, 1.5, -0.22), (7, 1.2, 0.3), (7, 1.2, -0.3)] * 5 + [(8, 0, 0)]
SLOW = [(8, 0, 0)] + [(14, 1.0, 0.0), (12, 1.0, 0.2), (12, 1.0, 0.0), (12, 1.0, -0.2), (9, 0.9, 0.3), (9, 0.9, -0.3)] * 4 + [(8, 0, 0)]


def between(a, b):
    return lambda t: a <= t < b


def back_by(r, clear_at, quiet=40.0):
    """Seconds after clear_at until GPS is passed on and stays passed on (for `quiet` seconds)."""
    after = [(t, p) for t, _, p in r['states'] if t >= clear_at]
    for i, (t, p) in enumerate(after):
        span = [q for u, q in after[i:] if u < t + quiet]
        if p and sum(span) >= 0.8 * len(span):
            return t - clear_at
    return float('inf')


def scenarios(seed=0):
    inside, door = between(110, 190), lambda t: 104 <= t < 110 or 190 <= t < 196
    return [
        ('open', 'good GPS in the open, LiDAR sees nothing to hold on to',
         make(seed + 1, LOOPS, lambda t: 'good', lambda t: 'trusted' if t < 40 else 'open'),
         [('GPS is used for most of the drive', lambda s, r: s['used'] > 60),
          ('the filter stays within 2 m of the truth (GPS itself is good to about 1 m)', lambda s, r: s['err_max'] < 2.0),
          ('no pull over %.1f m' % JUMP, lambda s, r: s['jumps_GPS'] == 0)]),
        ('building', 'good GPS, into a building for 80 s (bouncing at the door, then no signal), out again',
         make(seed + 2, LOOPS, lambda t: 'none' if inside(t) else ('bounce' if door(t) else 'good'),
              lambda t: 'trusted' if t < 40 or 100 <= t < 200 else 'open'),
         [('nothing is passed on inside', lambda s, r: not any(p for t, _, p in r['states'] if 112 <= t < 190)),
          ('GPS is back for good within 25 s of the signal clearing', lambda s, r: back_by(r, 196) <= 25),
          ('no new line-up is needed', lambda s, r: not any('LINING UP' in x for t, x in r['timeline'] if t > 196)),
          ('no pull over %.1f m going in or coming out' % JUMP, lambda s, r: s['jumps_GPS'] == 0),
          ('the filter stays within 1.5 m of the truth', lambda s, r: s['err_max'] < 1.5)]),
        ('bouncing', 'a building where the receiver keeps a "fix" that jumps around for 80 s',
         make(seed + 3, LOOPS, lambda t: 'bounce' if inside(t) else 'good', lambda t: 'trusted' if t < 40 or 100 <= t < 200 else 'open'),
         [('almost no bad fix is passed on', lambda s, r: s['bad_passed'] <= 3),
          ('no pull over %.1f m' % JUMP, lambda s, r: s['jumps_GPS'] == 0),
          ('GPS is back for good within 25 s of the signal clearing', lambda s, r: back_by(r, 190) <= 25)]),
        ('wandering', 'GPS that looks steady but slides sideways for 60 s, LiDAR sees nothing',
         make(seed + 4, LOOPS, lambda t: 'wander' if 120 <= t < 180 else 'good', lambda t: 'trusted' if t < 40 else 'open'),
         [('few fixes that are 3 m+ wrong get through', lambda s, r: s['bad_passed'] <= 12),
          ('the filter stays within 4 m of the truth', lambda s, r: s['err_max'] < 4.0)]),
        ('frozen', 'the position stops updating for 20 s while the car drives',
         make(seed + 5, LOOPS, lambda t: 'frozen' if 120 <= t < 140 else 'good', lambda t: 'trusted' if t < 40 else 'open'),
         [('the frozen position is not passed on for long', lambda s, r: sum(1 for t, _, p in r['states'] if p and 124 <= t < 140) <= 2),
          ('the filter stays within 2.5 m of the truth', lambda s, r: s['err_max'] < 2.5)]),
        ('slow', 'walking pace, receiver smooths its output (as on 3 Dec), LiDAR sees enough',
         make(seed + 6, SLOW, lambda t: 'smooth', lambda t: 'trusted'),
         [('no pull over %.1f m' % JUMP, lambda s, r: s['jumps_GPS'] == 0),
          ('GPS is held out nearly all the time (it does not follow the car at this pace)', lambda s, r: s['used'] < 15)]),
    ]


def run_sims(q):
    failed = 0
    for name, what, d, checks in scenarios():
        runs = [run(d, legacy, q) for legacy in (True, False)]
        sums = [summary(d, r) for r in runs]
        show('%s: %s' % (name.upper(), what), d, sums)
        for text, test in checks:
            ok = bool(test(sums[1], runs[1]))
            was = bool(test(sums[0], runs[0]))
            failed += not ok
            print('  %-4s NEW: %s%s' % ('PASS' if ok else 'FAIL', text, '' if was else '   (the old logic fails this)'))
    print('\n%s' % ('ALL CHECKS PASS' if not failed else '%d CHECK(S) FAIL' % failed))
    return failed


# ---------------------------------------------------------------- recordings
def load(bag):
    import rosbag2_py
    import yaml
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    want = {'/fix': 'sensor_msgs/msg/NavSatFix', '/odometry/local': 'nav_msgs/msg/Odometry',
            '/slam/pose': 'geometry_msgs/msg/PoseWithCovarianceStamped'}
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
    rows, t0 = {t: [] for t in want}, None
    yaw_of = g2m.yaw_of
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        t0 = t_ns if t0 is None else t0
        t = (t_ns - t0) * 1e-9
        m = deserialize_message(data, cls[topic])
        if topic == '/fix':
            rows[topic].append((t, m.latitude, m.longitude, 1.0 if m.status.status >= 0 else 0.0))
        elif topic == '/slam/pose':
            p, c = m.pose.pose, m.pose.covariance
            rows[topic].append((t, p.position.x, p.position.y, yaw_of(p.orientation),
                                math.sqrt(max(c[0], 1e-6)), math.sqrt(max(c[35], 1e-6))))
        else:
            p = m.pose.pose
            rows[topic].append((t, p.position.x, p.position.y, yaw_of(p.orientation), m.twist.twist.linear.x))
    return {'fix': np.array(rows['/fix']).reshape(-1, 4), 'slam': np.array(rows['/slam/pose']).reshape(-1, 6),
            'local': np.array(rows['/odometry/local']).reshape(-1, 5)}


def run_bag(bag, q):
    d = load(bag)
    if len(d['fix']) < 10 or len(d['local']) < 100 or len(d['slam']) < 5:
        print('\n%s: needs /fix, /odometry/local and /slam/pose (found %d, %d, %d messages)' % (
            bag, len(d['fix']), len(d['local']), len(d['slam'])))
        return
    runs = [run(d, legacy, q) for legacy in (True, False)]
    show('%s (%.0f s, %d fixes)' % (bag, d['local'][-1, 0] - d['local'][0, 0], len(d['fix'])), d,
         [summary(d, r) for r in runs])
    for label, r in zip(('OLD', 'NEW'), runs):
        print('  what the %s logic said (%d changes%s):' % (label, len(r['timeline']), ', first 14 shown' if len(r['timeline']) > 14 else ''))
        for t, text in r['timeline'][:14]:
            print('     %5.0f s  %s' % (t, text))


def main():
    args, q = [a for a in sys.argv[1:]], 0.05
    if '--q' in args:
        i = args.index('--q')
        q = float(args[i + 1])
        del args[i:i + 2]
    print('Stand-in filter: doubt about position grows by %.3f m2 per second between measurements%s' % (
        q, ' (robot_localization\'s default, what the car runs)' if q == 0.05 else ''))
    if not args:
        sys.exit(1 if run_sims(q) else 0)
    for bag in args:
        if not os.path.isdir(bag):
            print('\nRecording not found: %s' % bag)
            continue
        run_bag(bag, q)


if __name__ == '__main__':
    main()
