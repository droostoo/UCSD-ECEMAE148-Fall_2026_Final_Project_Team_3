#!/usr/bin/env python3
"""
localizer_report.py - is localizer 2 (the map filter) behaving, and what could be tuned?

    python3 localizer_report.py                                  # /home/projects/bags/outdoor_imu1
    python3 localizer_report.py /home/projects/bags/other_drive

Reads a recording made with godspeed.launch.py localizer2:=true. Nothing is replayed, the
car is not needed and nothing is changed: it prints findings and SUGGESTS settings.

  1. The recording   every input's rate and longest gap (a starved filter shows here)
  2. The drive       length, speeds, how long the car stood still
  3. Gyroscope       left-over drift while standing; wheels' turn rate against the gyro
  4. GPS             fix quality, when it went POOR / LINING UP / IN USE, its real scatter
  5. Shape           each path laid over the GPS fixes by its own best fit:
                     filter 2, SLAM alone, filter 1 (wheels + gyro). Filter 2 should be best.
  6. Filter 2        jumps, how hard the map->odom correction moves, whether it follows
                     SLAM or GPS, GPS timing (gps_delay_s) and heading
  7. Wheel speed     wheels against GPS speed at each speed driven (distance factor)
  8. Verdict         what looks right, what to look at, and the settings I would try

Also saves <recording>_localizer.png: the paths and GPS fixes on the map, and the distance
between filter 2 and GPS over time.

Marks:  ok = as it should be   LOOK = worth a look   BAD = not behaving
"""
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EARTH_A = 6378137.0
EARTH_E2 = 6.69437999014e-3

DEFAULTS = {'gps_delay_s': 0.3, 'antenna_x': 0.186, 'antenna_y': 0.050, 'gps_xy_std': 1.0,
            'xy_std': 0.05, 'open_xy_std': 3.0, 'min_points': 60, 'min_sectors': 4,
            'align_freeze_std_deg': 1.0, 'wheel_model_speed_scale': 1.046,
            'speed_to_erpm_gain': 4179.23, 'speed_to_erpm_offset': 256.33}


SETTINGS_IN = {'config/map_filter.yaml': ('gps_delay_s', 'antenna_x', 'antenna_y', 'gps_xy_std', 'xy_std', 'open_xy_std',
                                          'min_points', 'min_sectors', 'align_freeze_std_deg'),
               'config/fusion.yaml': ('wheel_model_speed_scale', 'speed_to_erpm_gain', 'speed_to_erpm_offset')}


def read_settings():
    """The car's own settings, from the config files next to this script (defaults if missing).
    Each one is read from the file it belongs to: fusion.yaml has a min_points of its own."""
    s = dict(DEFAULTS)
    for name, keys in SETTINGS_IN.items():
        try:
            text = open(os.path.join(HERE, name)).read()
        except OSError:
            continue
        for key in keys:
            m = re.search(r'^\s*%s:\s*([-+0-9.eE]+)' % re.escape(key), text, re.M)
            if m:
                s[key] = float(m.group(1))
    return s


# ---------------------------------------------------------------- small helpers
def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def at(track, t, col):
    return np.interp(t, track[:, 0], track[:, col])


def yaw_at(track, t, col=3):
    return np.interp(t, track[:, 0], np.unwrap(track[:, col]))


def rot(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def enu(lat, lon, lat0, lon0):
    la = math.radians(lat0)
    w = math.sqrt(1.0 - EARTH_E2 * math.sin(la) ** 2)
    east = math.radians(1.0) * EARTH_A / w * math.cos(la)
    north = math.radians(1.0) * EARTH_A * (1.0 - EARTH_E2) / w ** 3
    return np.column_stack([(lon - lon0) * east, (lat - lat0) * north])


def fit(src, dst, scale=False):
    """Best turn + shift (and size, if scale) laying 2D points src onto dst.
    -> (turn, size, function that applies it)"""
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - cs, dst - cd
    dot = float((a * b).sum())
    cross = float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum())
    turn = math.atan2(cross, dot)
    size = math.hypot(dot, cross) / max(float((a * a).sum()), 1e-9) if scale else 1.0
    r = rot(turn) * size
    return turn, size, (lambda p: (p - cs) @ r.T + cd)


def slope_through_zero(x, y):
    """y = k x  -> (k, how sure)"""
    sxx = float(np.dot(x, x))
    if len(x) < 3 or sxx <= 0:
        return None, None
    k = float(np.dot(x, y)) / sxx
    return k, float(np.sqrt(np.mean((y - k * x) ** 2) / sxx))


def line(x, y):
    """y = k x + c -> (k, c, how sure k, how sure c)"""
    if len(x) < 4 or np.ptp(x) <= 0:
        return None
    a = np.column_stack([x, np.ones(len(x))])
    sol, *_ = np.linalg.lstsq(a, y, rcond=None)
    res = y - a @ sol
    cov = np.linalg.inv(a.T @ a) * float(res @ res) / max(len(x) - 2, 1)
    return float(sol[0]), float(sol[1]), float(math.sqrt(cov[0, 0])), float(math.sqrt(cov[1, 1]))


def runs(mask, t, min_len):
    """Stretches where mask stays True for at least min_len seconds -> [(t0, t1), ...]"""
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = t[i]
        if start is not None and (not m or i == len(mask) - 1):
            end = t[i] if m else t[i - 1]
            if end - start >= min_len:
                out.append((float(start), float(end)))
            start = None
    return out


def inside(t, spans):
    m = np.zeros(len(t), bool)
    for a, b in spans:
        m |= (t >= a) & (t <= b)
    return m


def pct(v, q):
    return float(np.percentile(v, q)) if len(v) else float('nan')


# ---------------------------------------------------------------- reading the recording
WANT = {'/fix': 'sensor_msgs/msg/NavSatFix', '/vel': 'geometry_msgs/msg/TwistStamped',
        '/gps/map_pose': 'geometry_msgs/msg/PoseWithCovarianceStamped',
        '/gps/map_heading': 'sensor_msgs/msg/Imu', '/gps/map_status': 'std_msgs/msg/String',
        '/odometry/map': 'nav_msgs/msg/Odometry', '/odometry/local': 'nav_msgs/msg/Odometry',
        '/odom': 'nav_msgs/msg/Odometry', '/odom/with_cov': 'nav_msgs/msg/Odometry',
        '/slam/pose': 'geometry_msgs/msg/PoseWithCovarianceStamped', '/imu/data': 'sensor_msgs/msg/Imu'}
WIDTH = {'/fix': 5, '/vel': 2, '/gps/map_pose': 4, '/gps/map_heading': 3, '/odometry/map': 6,
         '/odometry/local': 6, '/odom': 6, '/odom/with_cov': 6, '/slam/pose': 5, '/imu/data': 2}


def load(bag):
    """-> dict: one numpy array per topic (first column = seconds from the start), plus
    'status' = [(t, text), ...] and 'missing' = topics that are not in the recording."""
    import rosbag2_py
    import yaml
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    storage, have = 'mcap', None
    try:
        with open(os.path.join(bag, 'metadata.yaml')) as f:
            info = yaml.safe_load(f)['rosbag2_bagfile_information']
        storage = info['storage_identifier']
        have = {x['topic_metadata']['name'] for x in info['topics_with_message_count']}
    except Exception:
        pass
    want = {t: n for t, n in WANT.items() if have is None or t in have}
    cls = {t: get_message(n) for t, n in want.items()}
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id=storage),
                rosbag2_py.ConverterOptions(input_serialization_format='cdr',
                                            output_serialization_format='cdr'))
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(want)))
    rows, status, t0 = {t: [] for t in WIDTH}, [], None
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        t0 = t_ns if t0 is None else t0
        t = (t_ns - t0) * 1e-9
        m = deserialize_message(data, cls[topic])
        if topic == '/fix':
            rows[topic].append((t, m.latitude, m.longitude, m.status.status,
                                math.sqrt(max(m.position_covariance[0], 0.0))))
        elif topic == '/vel':
            rows[topic].append((t, math.hypot(m.twist.linear.x, m.twist.linear.y)))
        elif topic == '/gps/map_status':
            status.append((t, m.data))
        elif topic == '/gps/map_heading':
            rows[topic].append((t, yaw_of(m.orientation), math.sqrt(max(m.orientation_covariance[8], 0.0))))
        elif topic == '/imu/data':
            rows[topic].append((t, m.angular_velocity.z))
        elif topic in ('/gps/map_pose', '/slam/pose'):
            p = m.pose.pose
            row = (t, p.position.x, p.position.y, yaw_of(p.orientation), math.sqrt(max(m.pose.covariance[0], 0.0)))
            rows[topic].append(row if topic == '/slam/pose' else (row[0], row[1], row[2], row[4]))
        else:
            p, tw = m.pose.pose, m.twist.twist
            rows[topic].append((t, p.position.x, p.position.y, yaw_of(p.orientation), tw.linear.x, tw.angular.z))
    d = {t: np.array(r, dtype=float).reshape(len(r), WIDTH[t]) for t, r in rows.items()}
    d['status'] = status
    d['missing'] = [t for t in WANT if t not in want]
    return d


# ---------------------------------------------------------------- the checks (no ROS below)
class Report:
    def __init__(self):
        self.lines, self.marks, self.suggest = [], {'ok': 0, 'LOOK': 0, 'BAD': 0}, []
        self.from_gps = False          # True while the checks that lean on GPS run

    def head(self, text):
        self.lines.append('\n' + text)

    def say(self, text, mark=None):
        if mark:
            self.marks[mark] += 1
        self.lines.append(('  %-4s ' % (mark or '')) + text)

    def tune(self, text, needs_gps=False):
        """needs_gps: the suggestion was worked out from GPS, so it only counts if GPS fitted the drive."""
        self.suggest.append((text, needs_gps or self.from_gps))


def check_rates(d, rep):
    rep.head('1. The recording')
    expect = {'/odometry/map': (25, 0.3), '/odometry/local': (25, 0.3), '/odom/with_cov': (30, 0.3),
              '/imu/data': (80, 0.2), '/fix': (0.8, 2.5)}       # /slam/pose only arrives while the car moves
    whole = max([float(d[t][-1, 0]) for t in WIDTH if len(d[t])] or [0.0])
    for topic in ('/odometry/map', '/odometry/local', '/odom/with_cov', '/imu/data', '/slam/pose', '/fix',
                  '/gps/map_pose', '/gps/map_heading'):
        a = d[topic]
        if topic.startswith('/gps/'):                      # these only arrive while GPS is in use
            rep.say('%-18s %d in the whole recording' % (topic, len(a)))
            continue
        if len(a) < 2:
            rep.say('%-18s none recorded' % topic, 'BAD' if topic in expect else None)
            continue
        dur = a[-1, 0] - a[0, 0]
        rate, gap = (len(a) - 1) / max(dur, 1e-6), float(np.diff(a[:, 0]).max())
        mark = None
        if topic in expect:
            mark = 'ok' if rate >= expect[topic][0] and gap <= expect[topic][1] else 'LOOK'
        rep.say('%-18s %6.1f per second, longest gap %.2f s' % (topic, rate, gap), mark)
    del whole
    slow = d['/odometry/map']
    if len(slow) > 2 and float(np.diff(slow[:, 0]).max()) > 0.3:
        rep.tune('Filter 2 stopped for %.1f s at some point: check the Pi\'s load during the drive '
                 '(uptime); with the camera on, try camera:=false.' % float(np.diff(slow[:, 0]).max()))


def find_still(d):
    w = d['/odom/with_cov'] if len(d['/odom/with_cov']) > 10 else d['/odom']
    if len(w) < 10:
        return []
    return runs(np.abs(w[:, 4]) < 0.02, w[:, 0], 3.0)


def check_drive(d, rep, still):
    rep.head('2. The drive')
    f = d['/odometry/map']
    if len(f) < 10:
        rep.say('No /odometry/map in the recording: filter 2 was not running.', 'BAD')
        return
    step = np.hypot(np.diff(f[:, 1]), np.diff(f[:, 2]))
    rep.say('%.0f s recorded, %.0f m driven (along filter 2\'s path), top speed %.1f m/s' % (
        f[-1, 0] - f[0, 0], step.sum(), np.abs(f[:, 4]).max()))
    rep.say('standing still: %d times, %.0f s in total; start to end %.1f m apart' % (
        len(still), sum(b - a for a, b in still), math.hypot(f[-1, 1] - f[0, 1], f[-1, 2] - f[0, 2])))


def check_gyro(d, rep, still):
    rep.head('3. Gyroscope')
    imu, w, raw, f = d['/imu/data'], d['/odom/with_cov'], d['/odom'], d['/odometry/map']
    if len(imu) < 100:
        rep.say('No /imu/data in the recording.', 'BAD')
        return {}
    out = {}
    if still:
        m = inside(imu[:, 0], [(a + 0.5, b - 0.5) for a, b in still if b - a > 2])
        if m.sum() > 50:
            bias = math.degrees(float(imu[m, 1].mean()))
            out['bias'] = bias
            rep.say('left-over drift while standing: %+.3f deg/s (%.1f deg per minute)' % (bias, bias * 60),
                    'ok' if abs(bias) < 0.05 else 'LOOK')
            if abs(bias) >= 0.05:
                rep.tune('Gyro drift while standing is %+.2f deg/s after zeroing: keep the car still for 2 s '
                         'after stopping so it can re-zero (it only zeroes when the wheels are stopped).' % bias)
        if len(f) > 10:
            drift = [abs(math.degrees(float(yaw_at(f, b) - yaw_at(f, a)))) / max(b - a, 1e-6) * 60
                     for a, b in still if b - a >= 5 and a >= f[0, 0] and b <= f[-1, 0]]
            if drift:
                rep.say('filter 2\'s heading while standing: turns %.1f deg per minute at worst' % max(drift),
                        'ok' if max(drift) < 2.0 else 'LOOK')
    for name, src in (('corrected wheels', w), ('raw wheels', raw)):
        if len(src) < 50:
            continue
        g = np.interp(src[:, 0], imu[:, 0], imu[:, 1])
        for side, sel in (('left', g > 0.2), ('right', g < -0.2)):
            sel = sel & (src[:, 4] > 0.3)
            k, err = slope_through_zero(g[sel], src[sel, 5]) if sel.sum() > 30 else (None, None)
            if k is not None:
                out[(name, side)] = k
                rep.say('%s turns: %s read x%.3f of the gyro (+/- %.3f)' % (side, name, k, err),
                        ('ok' if abs(k - 1) < 0.08 else 'LOOK') if name == 'corrected wheels' else None)
    if any(isinstance(k, tuple) and k[0] == 'corrected wheels' and abs(v - 1) >= 0.08 for k, v in out.items()):
        rep.tune('The corrected wheels\' turn rate is more than 8% from the gyro. It is only used if the gyro '
                 'stops sending, so this is low priority; the wheel model (left/right turn scale) could be refitted '
                 'against the gyro.')
    return out


STATES = ('NO FIX', 'POOR', 'LINING UP', 'IN USE')


def state_of(text):
    for s in STATES:
        if text.startswith('GPS ' + s):
            return s
    return '?'


def check_gps(d, rep, still):
    rep.head('4. GPS')
    fix, f, out = d['/fix'], d['/odometry/map'], {'in_use_at': None, 'turn': None}
    if len(fix) < 5:
        rep.say('No GPS fixes in the recording.', 'BAD')
        return out
    dur = fix[-1, 0] - fix[0, 0]
    kinds = ', '.join('%d x%d' % (k, (fix[:, 3] == k).sum()) for k in np.unique(fix[:, 3]).astype(int))
    rep.say('%d fixes, %.1f per second; fix type %s  (-1 none, 0 plain, 1 or 2 corrected)' % (
        len(fix), len(fix) / max(dur, 1), kinds))
    fix = fix[(fix[:, 3] >= 0) & np.isfinite(fix[:, 1]) & np.isfinite(fix[:, 2])]
    if len(fix) < 5:
        rep.say('The receiver never had a position.', 'BAD')
        return out
    e = enu(fix[:, 1], fix[:, 2], fix[0, 1], fix[0, 2])
    scatter = [float(np.hypot(*(e[m] - e[m].mean(axis=0)).T).std() if m.sum() > 3 else np.nan)
               for m in (inside(fix[:, 0], [s]) for s in still if s[1] - s[0] >= 5)]
    scatter = [s for s in scatter if s == s]
    if scatter:
        out['scatter'] = float(np.median(scatter))
        rep.say('scatter of the fixes while the car stood still: %.2f m (short-term noise only)' % out['scatter'])
    dist = np.concatenate([[0], np.cumsum(np.hypot(np.diff(f[:, 1]), np.diff(f[:, 2])))]) if len(f) > 1 else None
    last, spans = None, {}
    for i, (t, text) in enumerate(d['status']):
        s = state_of(text)
        nxt = d['status'][i + 1][0] if i + 1 < len(d['status']) else t + 1.0
        spans[s] = spans.get(s, 0.0) + (nxt - t)
        if s != last:
            driven = float(np.interp(t, f[:, 0], dist)) if dist is not None else float('nan')
            rep.say('%6.0f s, %4.0f m driven:  %s' % (t, driven, text))
            if s == 'IN USE' and out['in_use_at'] is None:
                out['in_use_at'], out['in_use_dist'] = t, driven
            last = s
        m = re.search(r'turn ([-+0-9.]+) deg known to ([0-9.]+) deg', text)
        if m:
            out['turn'], out['turn_std'], out['settled'] = float(m.group(1)), float(m.group(2)), 'settled' in text
    if not d['status']:
        rep.say('No /gps/map_status in the recording: gps_to_map was not running.', 'BAD')
        return out
    total = sum(spans.values())
    rep.say('time in each state: ' + ', '.join('%s %.0f%%' % (s, 100 * spans.get(s, 0) / total) for s in STATES))
    if out['in_use_at'] is None:
        rep.say('GPS never reached IN USE.', 'BAD')
        rep.tune('GPS never joined: read the last status line above. LINING UP needs about 25 m of driving with '
                 'turns; POOR means the fixes did not match the car\'s own motion.')
    else:
        rep.say('GPS joined after %.0f s and %.0f m' % (out['in_use_at'], out['in_use_dist']),
                'ok' if out['in_use_dist'] < 60 else 'LOOK')
        late = sum((d['status'][i + 1][0] - t) for i, (t, x) in enumerate(d['status'][:-1])
                   if t > out['in_use_at'] and state_of(x) in ('POOR', 'NO FIX'))
        if late > 0.05 * total:
            rep.say('after joining, GPS was held out again for %.0f s (POOR / NO FIX)' % late, 'LOOK')
    return out


def antenna_on(track, t, s):
    """Where the GPS antenna was on this track when a fix arriving at t was taken."""
    tt = np.clip(t - s['gps_delay_s'], track[0, 0], track[-1, 0])
    yaw = yaw_at(track, tt)
    x = at(track, tt, 1) + s['antenna_x'] * np.cos(yaw) - s['antenna_y'] * np.sin(yaw)
    y = at(track, tt, 2) + s['antenna_x'] * np.sin(yaw) + s['antenna_y'] * np.cos(yaw)
    return np.column_stack([x, y]), yaw


def spaced(points, gap=0.5):
    keep, last = [], None
    for i, p in enumerate(points):
        if last is None or math.hypot(*(p - last)) >= gap:
            keep.append(i)
            last = p
    return np.array(keep, int)


def check_shape(d, rep, s, gps):
    rep.head('5. Shape of each path against GPS (each laid over the fixes by its own best fit)')
    fix, out = d['/fix'], {}
    good = fix[(fix[:, 3] >= 0) & np.isfinite(fix[:, 1]) & np.isfinite(fix[:, 2])] if len(fix) else fix
    if len(good) < 15:
        rep.say('Too few GPS fixes to compare.', 'LOOK')
        return out
    e = enu(good[:, 1], good[:, 2], good[0, 1], good[0, 2])
    rep.say('%-26s %8s %8s %8s   %s' % ('', 'typical', '95%', 'worst', 'size against GPS'))
    for key, name in (('/odometry/map', 'filter 2 (the result)'), ('/slam/pose', 'SLAM alone'),
                      ('/odometry/local', 'filter 1 (wheels + gyro)')):
        tr = d[key]
        if len(tr) < 10:
            continue
        m = (good[:, 0] >= tr[0, 0]) & (good[:, 0] <= tr[-1, 0])
        ant, yaw = antenna_on(tr, good[m, 0], s)
        keep = spaced(ant)
        if len(keep) < 12:
            continue
        turn, _, put = fit(e[m][keep], ant[keep])
        _, size, _ = fit(e[m][keep], ant[keep], scale=True)
        res = put(e[m]) - ant
        dist = np.hypot(*res.T)
        noise = 1.4826 * float(np.median(np.abs(res - np.median(res, axis=0))))
        out['gps_noise'] = min(out.get('gps_noise', 1e9), noise)
        out[key] = {'typ': float(np.median(dist)), 'p95': pct(dist, 95), 'max': float(dist.max()), 'size': size,
                    'turn': math.degrees(turn), 't': good[m, 0], 'res': res, 'yaw': yaw, 'dist': dist,
                    'gps_on_map': put(e[m])}
        rep.say('%-26s %6.2f m %6.2f m %6.2f m   x%.3f' % (name, np.median(dist), pct(dist, 95), dist.max(), size))
    f2, sl, f1 = out.get('/odometry/map'), out.get('/slam/pose'), out.get('/odometry/local')
    if 'gps_noise' in out:
        rep.say('GPS scatter around the best-fitting path: %.2f m per direction (its real accuracy on this drive '
                'is no worse than this)' % out['gps_noise'])
    if f2 and sl:
        better = f2['typ'] <= sl['typ'] * 1.15 + 0.05
        rep.say('filter 2 is %s SLAM alone against GPS' % ('at least as good as' if better else 'WORSE than'),
                'ok' if better else 'BAD')
    if f2 and f1:
        rep.say('filter 1 alone drifts to %.1f m; filter 2 holds %.1f m' % (f1['max'], f2['max']),
                'ok' if f2['max'] <= max(f1['max'], 1.0) else 'LOOK')
    if f2:
        n = len(f2['dist']) // 3
        if n >= 5:
            a, b = float(np.median(f2['dist'][:n])), float(np.median(f2['dist'][-n:]))
            out['trend'] = (a, b)
            rep.say('filter 2 against GPS, first third of the drive %.2f m, last third %.2f m' % (a, b),
                    'ok' if b < 2 * a + 0.5 else 'LOOK')
        if abs(f2['size'] - 1) > 0.015:
            rep.say('the map is %.1f%% %s than GPS says' % (abs(f2['size'] - 1) * 100,
                                                            'larger' if f2['size'] > 1 else 'smaller'), 'LOOK')
            rep.tune('Filter 2\'s path is x%.3f the size GPS measures. If section 7 agrees, change '
                     'wheel_model_speed_scale accordingly; if section 7 says the wheels are right, SLAM is '
                     'stretching the map.' % f2['size'])
        if gps.get('turn') is not None:
            diff = math.degrees(wrap(math.radians(f2['turn'] - gps['turn'])))
            out['turn_diff'] = diff
            rep.say('turn between east/north and the map: the car settled on %+.1f deg, the whole drive says '
                    '%+.1f deg (%.1f deg apart)' % (gps['turn'], f2['turn'], abs(diff)),
                    'ok' if abs(diff) < 1.5 else 'LOOK')
            if abs(diff) >= 1.5:
                rep.tune('The line-up between GPS and the map was %.1f deg off the whole-drive value (at 50 m that '
                         'is %.1f m). Try align_freeze_std_deg: %.1f (was %.1f) in map_filter.yaml so it keeps '
                         'refining for longer.' % (abs(diff), 50 * math.radians(abs(diff)),
                                                   s['align_freeze_std_deg'] / 2, s['align_freeze_std_deg']))
    return out


def check_filter(d, rep, s, gps, shape):
    rep.head('6. Filter 2')
    f, loc, slam, gm, gh, imu = (d['/odometry/map'], d['/odometry/local'], d['/slam/pose'], d['/gps/map_pose'],
                                 d['/gps/map_heading'], d['/imu/data'])
    out = {}
    if len(f) < 10:
        return out
    # SLAM's own corrections (loop closures, or a wrong match): its position moves further than the car did
    hops = []
    if len(slam) > 3:
        own = np.hypot(np.diff(at(loc, slam[:, 0], 1)), np.diff(at(loc, slam[:, 0], 2))) if len(loc) > 10 else 0
        size = np.hypot(np.diff(slam[:, 1]), np.diff(slam[:, 2])) - own
        hops = [(float(slam[i + 1, 0]), float(size[i])) for i in np.where(size > 0.5)[0]]
    out['hops'] = hops
    at_hop = lambda t: any(abs(t - h) < 1.5 for h, _ in hops)

    dt = np.diff(f[:, 0])
    step = np.hypot(np.diff(f[:, 1]), np.diff(f[:, 2]))
    speed = np.maximum(np.abs(f[:-1, 4]), np.abs(f[1:, 4]))
    extra = step - 1.5 * speed * dt - 0.02
    jumps = np.where(extra > 0.25)[0]
    out['jumps'] = [(float(f[i + 1, 0]), float(step[i])) for i in jumps]
    unexplained = [(t, x) for t, x in out['jumps'] if not at_hop(t)]
    if len(jumps) == 0:
        rep.say('position: no sudden jumps (largest step beyond what speed explains: %.2f m)' % max(extra.max(), 0),
                'ok')
    elif not unexplained:
        rep.say('position: %d sudden move(s), biggest %.2f m, all at moments SLAM corrected itself (%s). That is SLAM '
                'straightening its map; look at the map to see whether it was right.' % (
                    len(jumps), step[jumps].max(), ', '.join('%.0f s' % t for t, _ in hops[:6])), 'LOOK')
    else:
        near = sum(1 for t, _ in unexplained if gps.get('in_use_at') is not None and abs(t - gps['in_use_at']) < 3)
        big = max(x for _, x in unexplained)
        rep.say('position: %d sudden jumps that SLAM does not explain, biggest %.2f m; at %s%s' % (
            len(unexplained), big, ', '.join('%.0f s' % t for t, _ in unexplained[:6]),
            ' (%d of them when GPS joined)' % near if near else ''), 'BAD' if big > 1 else 'LOOK')
    if len(imu) > 100:
        turned = np.interp(f[:, 0], imu[:, 0], np.concatenate([[0], np.cumsum(imu[1:, 1] * np.diff(imu[:, 0]))]))
        k = max(1, int(round(0.5 / max(float(np.median(dt)), 1e-3))))
        yaw = np.unwrap(f[:, 3])
        twist = np.degrees(np.abs((yaw[k:] - yaw[:-k]) - (turned[k:] - turned[:-k])))
        calm = np.array([not at_hop(t) for t in f[k:, 0]]) if hops else np.ones(len(twist), bool)
        worst = float(twist[calm].max()) if calm.any() else 0.0
        out['yaw_twist'] = worst
        rep.say('heading: moves at most %.1f deg in half a second beyond what the gyro measured%s' % (
            worst, '' if not hops else ' (%.1f deg at SLAM\'s corrections)' % twist.max()),
            'ok' if worst < 3 else ('LOOK' if worst < 8 else 'BAD'))
    if len(loc) > 10:
        t = f[:, 0][(f[:, 0] >= loc[0, 0]) & (f[:, 0] <= loc[-1, 0])]
        cy = yaw_at(f, t) - yaw_at(loc, t)
        lx, ly = at(loc, t, 1), at(loc, t, 2)
        cx = at(f, t, 1) - (np.cos(cy) * lx - np.sin(cy) * ly)
        cyy = at(f, t, 2) - (np.sin(cy) * lx + np.cos(cy) * ly)
        k = max(1, int(round(1.0 / max(float(np.median(np.diff(t))), 1e-3))))
        if len(t) > 2 * k:
            # how far the correction alone moves the car on the map within 1 s:
            # where the car is now, against where the correction of 1 s ago would put it
            px, py = at(f, t, 1)[k:], at(f, t, 2)[k:]
            old_x = np.cos(cy[:-k]) * lx[k:] - np.sin(cy[:-k]) * ly[k:] + cx[:-k]
            old_y = np.sin(cy[:-k]) * lx[k:] + np.cos(cy[:-k]) * ly[k:] + cyy[:-k]
            shift = np.hypot(px - old_x, py - old_y)
            calm = np.array([not at_hop(u) for u in t[k:]]) if hops else np.ones(len(shift), bool)
            worst = float(shift[calm].max()) if calm.any() else 0.0
            out['corr_1s'] = worst
            out['corr_t'] = float(t[k:][calm][int(np.argmax(shift[calm]))]) if calm.any() else 0.0
            rep.say('map -> odom correction: moves the car on the map by at most %.2f m in any one second (at %.0f s; '
                    'typical %.3f m)%s; heading corrected by %.1f deg over the drive' % (
                        worst, out['corr_t'], np.median(shift),
                        '' if not hops else ', and %.2f m at SLAM\'s corrections' % shift.max(),
                        math.degrees(abs(cy[-1] - cy[0]))),
                    'ok' if worst < 0.5 else ('LOOK' if worst < 1.5 else 'BAD'))
    if len(slam) > 5:
        m = (slam[:, 0] >= f[0, 0]) & (slam[:, 0] <= f[-1, 0])
        ds = np.hypot(at(f, slam[m, 0], 1) - slam[m, 1], at(f, slam[m, 0], 2) - slam[m, 2])
        sure = slam[m, 4] < 0.5 * (s['xy_std'] + s['open_xy_std'])
        out['slam_sure'] = float(sure.mean())
        rep.say('SLAM was trusted (LiDAR saw enough) for %.0f%% of its positions, open ground for %.0f%%' % (
            100 * sure.mean(), 100 * (1 - sure.mean())))
        if sure.any():
            rep.say('distance filter 2 <-> SLAM while SLAM is trusted: typical %.2f m, worst %.2f m' % (
                np.median(ds[sure]), ds[sure].max()))
            out['slam_follow'] = float(np.median(ds[sure]))
        if (~sure).any():
            rep.say('distance filter 2 <-> SLAM on open ground:        typical %.2f m, worst %.2f m' % (
                np.median(ds[~sure]), ds[~sure].max()))
        bad = [(t, x) for t, x in hops if bool(np.interp(t, slam[:, 0], (slam[:, 4] < 0.5 * (s['xy_std'] + s['open_xy_std'])).astype(float)) > 0.5)]
        out['slam_hops'] = len(bad)
        rep.say('SLAM corrections over 0.5 m (beyond the car\'s own motion) while trusted: %d%s' % (
            len(bad), '' if not bad else ', biggest %.1f m at %.0f s' % max((x, t) for t, x in bad)),
            'ok' if not bad else 'LOOK')
        if len(bad) > 3:
            rep.tune('SLAM corrected itself %d times by more than 0.5 m while it was being trusted at %.2f m. If the map '
                     'shows doubled walls, raise min_points (now %d) and/or min_sectors (now %d) in map_filter.yaml so '
                     'open ground is recognised sooner, e.g. min_points: %d, min_sectors: %d.' % (
                         len(bad), s['xy_std'], s['min_points'], s['min_sectors'],
                         int(s['min_points'] * 1.5), int(s['min_sectors']) + 1))
    rep.from_gps = True
    if len(gm) > 5:
        m = (gm[:, 0] >= f[0, 0]) & (gm[:, 0] <= f[-1, 0])
        g = gm[m]
        yaw = yaw_at(f, g[:, 0])
        rx, ry = g[:, 1] - at(f, g[:, 0], 1), g[:, 2] - at(f, g[:, 0], 2)
        along, across = rx * np.cos(yaw) + ry * np.sin(yaw), -rx * np.sin(yaw) + ry * np.cos(yaw)
        v = at(f, g[:, 0], 4)
        dist = np.hypot(rx, ry)
        out['gps_res'] = (g[:, 0], dist)
        rep.say('GPS positions given to the filter: %d. Filter 2 sat typically %.2f m from them (95%% %.2f m, '
                'worst %.2f m); they were given as +/- %.2f m' % (len(g), np.median(dist), pct(dist, 95), dist.max(),
                                                                 np.median(g[:, 3])))
        rep.say('   of that, along the direction of travel %+.2f m on average, sideways %+.2f m' % (
            along.mean(), across.mean()), 'ok' if abs(along.mean()) < 0.5 and abs(across.mean()) < 0.5 else 'LOOK')
        mv = v > 0.5
        fitted = line(v[mv], along[mv]) if mv.sum() > 25 and np.ptp(v[mv]) > 1.5 else None
        if fitted:
            k, c, ek, ec = fitted
            out['delay_err'] = (-k, ek)
            rep.say('   GPS timing: the fixes look %.2f s (+/- %.2f) %s than gps_delay_s = %.2f assumes' % (
                abs(k), ek, 'older' if k < 0 else 'newer', s['gps_delay_s']),
                'ok' if abs(k) < max(0.1, 2 * ek) else 'LOOK')
            if abs(k) >= max(0.1, 2 * ek):
                rep.tune('GPS fixes are about %.2f s %s than assumed. Try gps_delay_s: %.2f (was %.2f) in '
                         'map_filter.yaml.' % (abs(k), 'older' if k < 0 else 'newer',
                                               max(0.0, s['gps_delay_s'] - k), s['gps_delay_s']))
        else:
            rep.say('   GPS timing: not enough speed variety with GPS in use to measure it')
        spread = 1.4826 * float(np.median(np.abs(np.concatenate([along - np.median(along), across - np.median(across)]))))
        out['gps_spread'] = spread
        rep.say('   scatter of GPS around filter 2: %.2f m per direction' % spread)
    elif gps.get('in_use_at') is not None:
        rep.say('GPS was IN USE only briefly: %d positions were passed to the filter, too few to judge.' % len(gm))
    if len(gh) > 5:
        dy = np.degrees([wrap(a) for a in yaw_at(f, gh[:, 0]) - gh[:, 1]])
        out['head_bias'] = float(np.median(dy))
        rep.say('heading against GPS direction of travel (%d straights): filter 2 is %+.1f deg off on average, '
                'typically within %.1f deg' % (len(gh), np.median(dy), np.median(np.abs(dy - np.median(dy)))),
                'ok' if abs(np.median(dy)) < 2 else 'LOOK')
        if abs(np.median(dy)) >= 2:
            rep.tune('Filter 2\'s heading sits %+.1f deg from the GPS direction of travel on straights. That is the '
                     'SLAM map\'s heading against the GPS line-up; see the line-up check in section 5.' % np.median(dy))
    rep.from_gps = False
    return out


def check_speed(d, rep, s):
    rep.head('7. Wheel speed against GPS speed')
    raw, vel = d['/odom'], d['/vel']
    out = {}
    if len(raw) < 100 or len(vel) < 20:
        rep.say('Not enough /odom or /vel in the recording.', 'LOOK')
        return out
    t = vel[:, 0]
    t = t[(t - 1.5 > raw[0, 0]) & (t + 1.5 < raw[-1, 0])]
    w, lo, hi, g = [], [], [], np.interp(t, vel[:, 0], vel[:, 1])
    for ti in t:
        seg = raw[(raw[:, 0] >= ti - s['gps_delay_s'] - 1.0) & (raw[:, 0] <= ti - s['gps_delay_s'] + 1.0), 4]
        w.append(seg.mean() if len(seg) else np.nan)
        lo.append(seg.min() if len(seg) else np.nan)
        hi.append(seg.max() if len(seg) else np.nan)
    w, lo, hi = np.array(w), np.array(lo), np.array(hi)
    steady = (w > 0.5) & (hi - lo < 0.25) & np.isfinite(w)
    if steady.sum() < 8:
        rep.say('Too few seconds at a steady speed to compare (needs straights held for a few seconds).', 'LOOK')
        return out
    w, g = w[steady], g[steady]
    scale_now = s['wheel_model_speed_scale']
    offset = s['speed_to_erpm_offset'] / s['speed_to_erpm_gain']
    rep.say('%-22s %8s %10s %10s %10s' % ('wheel speed (raw)', 'seconds', 'wheels', 'GPS', 'GPS/wheels'))
    for a, b in ((0.5, 1.5), (1.5, 2.75), (2.75, 9.0)):
        m = (w >= a) & (w < b)
        if m.sum() >= 3:
            rep.say('%-22s %8d %8.2f m/s %6.2f m/s %9.3f' % ('%.1f to %.1f m/s' % (a, min(b, w.max())), m.sum(),
                                                             w[m].mean(), g[m].mean(), g[m].mean() / w[m].mean()))
    fast = w >= 1.5
    out['fast'] = int(fast.sum())
    if fast.sum() < 10:
        k, ek = slope_through_zero(w, g)
        out['scale'] = (k, ek)
        rep.say('at these speeds GPS = x%.3f wheels (+/- %.3f); the car uses x%.3f' % (k, ek, scale_now))
        rep.say('Driven too slowly to judge the wheels: this receiver reads low below about 1.5 m/s (on 2 Dec and '
                '3 Dec alike). Hold 2 m/s and 3.5 m/s for a few seconds each for this check.', 'LOOK')
        return out
    w, g = w[fast], g[fast]
    k, ek = slope_through_zero(w, g)
    out['scale'] = (k, ek)
    res_scale = float(np.sqrt(np.mean((g - scale_now * w) ** 2)))
    res_off = float(np.sqrt(np.mean((g - (w + offset)) ** 2)))
    rep.say('from the %d steady seconds at 1.5 m/s and above: GPS = x%.3f wheels (+/- %.3f). The car uses x%.3f.' % (
        fast.sum(), k, ek, scale_now), 'ok' if abs(k - scale_now) < max(0.01, 2 * ek) else 'LOOK')
    fitted = line(w, g) if np.ptp(w) > 1.0 else None
    if fitted:
        a, c, ea, ec = fitted
        out['line'] = fitted
        rep.say('factor and fixed part:     GPS = x%.3f wheels %+.3f m/s (+/- %.3f and %.3f)' % (a, c, ea, ec))
        rep.say('which fits this drive better: "x%.3f" misses by %.3f m/s, "+%.3f m/s fixed" misses by %.3f m/s' % (
            scale_now, res_scale, offset, res_off))
        if abs(c) > max(0.03, 2 * ec):
            rep.tune('Wheel speed needs a fixed part as well as a factor: GPS = x%.3f wheels %+.3f m/s. The model in '
                     'fusion_helpers.py only has a factor; I can add the fixed part (the VESC speed offset is %.3f '
                     'm/s).' % (a, c, offset))
        elif abs(k - scale_now) >= max(0.01, 2 * ek):
            rep.tune('Try wheel_model_speed_scale: %.3f (was %.3f) in fusion.yaml.' % (k, scale_now))
    else:
        rep.say('Only one speed above 1.5 m/s was held steady, so a fixed part cannot be told from a factor.')
        if abs(k - scale_now) >= max(0.01, 2 * ek):
            rep.tune('At the one speed driven, try wheel_model_speed_scale: %.3f (was %.3f); hold 2 m/s and 3.5 m/s '
                     'to confirm.' % (k, scale_now))
    return out


def verdict(rep, s, gps, shape, filt):
    rep.from_gps = True
    f2, sl = shape.get('/odometry/map'), shape.get('/slam/pose')
    lined_up = abs(shape.get('turn_diff', 0.0)) < 1.5
    if 'gps_noise' in shape and gps.get('in_use_at') is not None and lined_up:
        noise = shape['gps_noise']
        want = min(3.0, max(0.5, round(noise * 1.5 * 10) / 10))
        if want < 0.7 * s['gps_xy_std'] or want > 1.4 * s['gps_xy_std']:
            rep.tune('GPS scattered %.2f m around the best-fitting path, and is given to the filter as +/- %.2f m. Try '
                     'gps_xy_std: %.1f in map_filter.yaml (1.5 x the scatter, because GPS errors come in slow waves; '
                     '%s).' % (noise, s['gps_xy_std'], want,
                               'GPS gets more say' if want < s['gps_xy_std'] else 'GPS gets less say'))
    if 'gps_res' in filt and f2 and float(np.median(filt['gps_res'][1])) > 1.5 * f2['typ'] + 0.3:
        rep.tune('The GPS positions the car computed sat %.1f m from filter 2, but the same fixes fit its path to '
                 '%.1f m when laid over it afresh: the line-up (turn and shift between GPS and the map) was off, not '
                 'the GPS.' % (float(np.median(filt['gps_res'][1])), f2['typ']))
    if f2 and sl and filt.get('slam_sure', 0) > 0.5 and sl['p95'] > 2.0 and f2['p95'] > 0.8 * sl['p95']:
        rep.tune('SLAM alone bends up to %.1f m away from GPS, and filter 2 follows it (%.1f m): with SLAM at '
                 '+/- %.2f m and GPS at +/- %.1f m, GPS has almost no say while the LiDAR sees enough. Outdoors try '
                 'xy_std: 0.3 under slam_pose_relay in map_filter.yaml (indoors keep 0.05).' % (
                     sl['p95'], f2['p95'], s['xy_std'], s['gps_xy_std']))
    trend = shape.get('trend')
    if trend and trend[1] >= 2 * trend[0] + 0.5:
        rep.tune('Filter 2 drifted away from GPS during the drive (%.2f m early, %.2f m late): the map is slowly '
                 'bending. Same remedy as above: let GPS count for more against SLAM outdoors.' % trend)
    rep.head('8. Verdict')
    rep.say('%d checks ok, %d to look at, %d not behaving' % (rep.marks['ok'], rep.marks['LOOK'], rep.marks['BAD']))
    if rep.marks['BAD']:
        rep.say('Localizer 2 is NOT behaving as it should on this drive: see the BAD lines above.')
    elif rep.marks['LOOK']:
        rep.say('Localizer 2 works, with points to look at (LOOK lines above).')
    else:
        rep.say('Localizer 2 behaved as it should on this drive.')
    rep.from_gps = False
    gps_fits = bool(f2) and f2['typ'] <= 2.0 and abs(f2['size'] - 1.0) <= 0.10
    keep = [text for text, needs_gps in rep.suggest if gps_fits or not needs_gps]
    dropped = len(rep.suggest) - len(keep)
    rep.head('Settings I would try (from this one drive; change one at a time and drive again)')
    if f2 and not gps_fits:
        rep.say('GPS did not fit the car\'s path on this drive (typically %.1f m off, size x%.2f), so nothing about '
                'the wheels, the GPS timing or the line-up can be concluded from it; %d suggestion(s) that leaned on '
                'GPS are left out. For those, drive at 2 m/s or more in the open.' % (f2['typ'], f2['size'], dropped))
    if not keep:
        rep.say('Nothing%s.' % (' else' if dropped else ': no setting stands out as wrong'))
    for i, text in enumerate(keep, 1):
        rep.say('%d. %s' % (i, text))
    rep.suggest = keep


# ---------------------------------------------------------------- picture
def draw(path, d, shape, filt, gps):
    try:
        import cv2
    except ImportError:
        return False
    f, slam = d['/odometry/map'], d['/slam/pose']
    f2 = shape.get('/odometry/map')
    if len(f) < 10:
        return False
    pts = [f[:, 1:3]] + ([slam[:, 1:3]] if len(slam) else []) + ([f2['gps_on_map']] if f2 else [])
    allp = np.vstack(pts)
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    scale, pad = 900.0 / max(float((hi - lo).max()), 1.0), 40
    size = ((hi - lo) * scale).astype(int) + 2 * pad
    width, strip = max(int(size[0]), 760), 200
    img = np.full((int(size[1]) + 90 + strip, width, 3), 255, np.uint8)
    px = lambda xy: np.column_stack([(xy[:, 0] - lo[0]) * scale + pad,
                                     size[1] - pad - (xy[:, 1] - lo[1]) * scale]).astype(np.int32)
    if len(slam) > 1:
        cv2.polylines(img, [px(slam[:, 1:3]).reshape(-1, 1, 2)], False, (90, 170, 60), 1)
    cv2.polylines(img, [px(f[:, 1:3]).reshape(-1, 1, 2)], False, (200, 80, 30), 2)
    if f2:
        used = f2['t'] >= (gps.get('in_use_at') or 1e18)
        for p, u in zip(px(f2['gps_on_map']), used):
            cv2.circle(img, (int(p[0]), int(p[1])), 3, (60, 60, 60) if u else (60, 60, 230), -1)
    if gps.get('in_use_at') is not None:
        p = px(np.array([[at(f, gps['in_use_at'], 1), at(f, gps['in_use_at'], 2)]]))[0]
        cv2.circle(img, (int(p[0]), int(p[1])), 9, (0, 160, 0), 2)
        cv2.putText(img, 'GPS joined', (int(p[0]) + 12, int(p[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 130, 0), 1)
    y0 = int(size[1])
    cv2.line(img, (pad, y0 + 15), (pad + int(10 * scale), y0 + 15), (0, 0, 0), 2)
    cv2.putText(img, '10 m', (pad + int(10 * scale) + 8, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    for i, (label, col) in enumerate((('filter 2', (200, 80, 30)), ('SLAM alone', (90, 170, 60)),
                                      ('GPS used (best fit)', (60, 60, 60)), ('GPS before joining', (60, 60, 230)))):
        cv2.putText(img, label, (pad + 180 * i, y0 + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    # strip: distance between filter 2 and GPS over time
    top, bottom, t1 = y0 + 80, y0 + 70 + strip - 30, float(f[-1, 0])
    tx = lambda t: int(pad + (width - 2 * pad) * t / max(t1, 1.0))
    series = f2 and (f2['t'], f2['dist'])
    full = max(2.0, float(series[1].max()) if series else 2.0)
    ty = lambda v: int(bottom - (bottom - top) * min(v, full) / full)
    cv2.rectangle(img, (pad, top), (width - pad, bottom), (180, 180, 180), 1)
    cv2.putText(img, 'filter 2 to GPS (best fit), 0 to %.0f m, over the %.0f s of the drive' % (full, t1),
                (pad, top - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    if series:
        line_pts = np.array([[tx(t), ty(v)] for t, v in zip(*series)], np.int32)
        cv2.polylines(img, [line_pts.reshape(-1, 1, 2)], False, (200, 80, 30), 1)
    if gps.get('in_use_at') is not None:
        cv2.line(img, (tx(gps['in_use_at']), top), (tx(gps['in_use_at']), bottom), (0, 160, 0), 1)
    for t, _ in filt.get('jumps', [])[:20]:
        cv2.line(img, (tx(t), top), (tx(t), bottom), (40, 40, 230), 1)
    cv2.imwrite(path, img)
    return True


def analyse(d, settings):
    rep = Report()
    if d.get('missing'):
        rep.lines.append('Not in this recording: ' + ', '.join(d['missing']))
    still = find_still(d)
    check_rates(d, rep)
    check_drive(d, rep, still)
    gyro = check_gyro(d, rep, still)
    gps = check_gps(d, rep, still)
    rep.from_gps = True
    shape = check_shape(d, rep, settings, gps)
    rep.from_gps = False
    filt = check_filter(d, rep, settings, gps, shape)
    rep.from_gps = True
    speed = check_speed(d, rep, settings)
    rep.from_gps = False
    verdict(rep, settings, gps, shape, filt)
    return rep, {'gyro': gyro, 'gps': gps, 'shape': shape, 'filter': filt, 'speed': speed}


def main():
    bag = sys.argv[1] if len(sys.argv) > 1 else '/home/projects/bags/outdoor_imu1'
    if not os.path.isdir(bag):
        sys.exit('Recording not found: %s' % bag)
    settings = read_settings()
    print('Recording: %s' % bag)
    print('Settings read: gps_delay_s %.2f, gps_xy_std %.1f, SLAM xy_std %.2f (open ground %.1f), speed scale x%.3f' % (
        settings['gps_delay_s'], settings['gps_xy_std'], settings['xy_std'], settings['open_xy_std'],
        settings['wheel_model_speed_scale']))
    d = load(bag)
    rep, found = analyse(d, settings)
    print('\n'.join(rep.lines))
    png = bag.rstrip('/') + '_localizer.png'
    if draw(png, d, found['shape'], found['filter'], found['gps']):
        print('\nSaved %s' % png)


if __name__ == '__main__':
    main()
