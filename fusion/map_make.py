#!/usr/bin/env python3
"""
map_make.py - build a map with all its layers from a recording, position first.     (new in v48)

    python3 map_make.py <name>                  after godspeed_map.launch.py name:=<name>: from its map pack (about a
                                                minute), or from the recording if there is no pack (6 minutes)
    python3 map_make.py <name> --full           from the recording even though there is a pack (after changing
                                                the depth or terrain settings: the pack was judged with the old ones)
    python3 map_make.py --pack pack.npz <name> --dir .       anywhere, e.g. on a Mac: needs numpy, scipy, opencv only
    python3 map_make.py <recording> <name>
    python3 map_make.py /home/projects/bags/plaza2 plaza_v5
    python3 map_make.py /home/projects/bags/plaza2 plaza_v5 --no-layers      LiDAR map only (about 2 minutes)

No launch, no replay, no SLAM: it reads the recording and computes. The car's launch may be running.
  1. The path: wheels + gyro (/odometry/local), corrected wherever a 12 m piece of the LiDAR picture
     fits onto what the earlier pieces mapped (map_core.py). Where nothing fits (open ground) the
     wheels + gyro path is kept.
  2. The LiDAR map: every scan painted at its corrected place.
  3. The camera layers, painted at the corrected place too:
        /terrain/labels        -> terrain layer (road, sidewalk, grass, vegetation)     terrain_map.py
        /oak/stereo/image_raw  -> obstacles                                              obstacle_grid.py
                               -> ramps, steps, stairs, drops                            depth_terrain.py
Result: /home/projects/maps/<name>/ in map_save.py's format (lidar.pgm + lidar.yaml, layers.npz with
every layer and the combined cost, picture.png, info.txt) plus path.csv, the corrected path.
map_play.py <name> puts it on the air for a route planner.

    --with REC         merge another recording into the same map (repeat for more). It must share ground with
                       the first: 10 to 15 m with the same walls in view, anywhere along the drive. It is found
                       on the first one's map by itself (it need not start in the same place), fitted onto it,
                       and every layer is voted from all the recordings together.
                           map_make.py plaza5 plaza_all --with plaza2
    --position P       where the car's position comes from:
                         fitted      (default) wheels + gyro, corrected by fitting pieces of the LiDAR picture
                         localizer2  the position localizer2 gave while driving (/odometry/map), as it is
                         wheels      wheels + gyro only, no correction
                       The map is made the same way in all three: every sensor painted at that position,
                       each cell taking what most pictures agree on. On plaza2 localizer2's position had
                       SLAM's heading faults in it and gave doubled walls; fitted gave single walls.
    --path FILE        take the position from a file instead: the trajectory.csv a replay wrote
                       (/home/projects/replays/<name>/trajectory.csv), to judge that replay's localizer2
    --depth-every N    use every Nth depth picture (default 2: about 5 a second, as on the car)
    --scans FILE       work from a file made by scan_export.py instead of a recording (no ROS needed)
    --sample FILE      camera pictures from a file made by depth_sample.py (a test: 40 pictures only)

Checked on ONE recording (plaza2, 7 Dec). The settings of the camera layers are those of
config/fusion.yaml; the depth layers have not been tuned on real pictures yet.
"""
import argparse
import csv
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import map_core as mc                                   # noqa: E402
import map_save                                         # noqa: E402

DEPTH, DEPTH_INFO = '/oak/stereo/image_raw', '/oak/stereo/camera_info'
LABELS, LABELS_INFO = '/terrain/labels', '/terrain/camera_info'


def settings(section):
    try:
        import yaml
        with open(os.path.join(HERE, 'config', 'fusion.yaml')) as f:
            return yaml.safe_load(f)[section]['ros__parameters']
    except Exception:
        return {}


def path_from_file(path, time0):
    """A path written by a replay (trajectory.csv: map_t, map_x, map_y, map_yaw_deg, clock times) or by
    map_make.py (path.csv: t_s, map_x, ...) -> rows of t (seconds as in the scans), x, y, heading."""
    p = np.genfromtxt(path, delimiter=',', names=True)
    names = p.dtype.names
    t = p['t_s'] if 't_s' in names else p['map_t'] - time0
    ok = np.isfinite(t) & np.isfinite(p['map_x'])
    return np.column_stack([t[ok], p['map_x'][ok], p['map_y'][ok], np.radians(p['map_yaw_deg'][ok])])


def path_and_map(data, say=print, position='fitted', base=None):
    """data: what scan_export.pack() gives. -> dict with the path used and the LiDAR map.
    position: 'fitted' wheels + gyro corrected by fitting pieces; 'wheels' wheels + gyro as driven;
              'localizer2' the position localizer2 gave while driving (/odometry/map), used as it is."""
    L = data.get('map', np.zeros((0, 0))) if position == 'localizer2' else data['local']
    if position == 'file':
        L = data['path']
    if len(L) < 10:
        raise SystemExit('The recording has no %s: no path to build on.'
                         % ('/odometry/map (was localizer2:=true?)' if position == 'localizer2' else '/odometry/local'))
    name = 'scan' if len(data['scan_t']) else 'raw'
    if not len(data[name + '_t']):
        raise SystemExit('The recording has no LiDAR scans.')
    t = data[name + '_t']
    keep = (t >= L[0, 0]) & (t <= L[-1, 0])
    ts, mm = t[keep], data[name + '_mm'][keep]
    a0, da = data[name + '_angle_min'][keep], data[name + '_angle_step'][keep]
    odom = mc.interp_pose(ts, L[:, 0], L[:, 1], L[:, 2], L[:, 3])
    pieces = mc.Pieces(mm, a0, da, odom)
    say('  %d scans, %.0f m driven, cut into %d pieces' % (len(ts), pieces.s[-1], len(pieces.idx)))

    def progress(k, n, fitted, sc, shift, turn):
        if (k + 1) % 25 == 0 or k + 1 == n:
            say('  piece %d of %d' % (k + 1, n))
    found = None
    if base is not None:                                    # a further recording: find it on the map made so far
        best = None
        for k in list(range(0, min(len(pieces.idx), 40), 4)) + list(range(40, len(pieces.idx), 10)):
            r = mc.locate(base, pieces.clouds[k])
            if r is not None and (best is None or r[1] * min(r[2], 1.5) > best[1][1] * min(best[1][2], 1.5)):
                best = (k, r)
            if best is not None and k >= 36 and best[1][1] >= 0.6 and best[1][2] >= 1.2:
                break                                       # clear enough: no need to try the whole drive
        if best is None or best[1][1] < 0.45 or best[1][2] < 1.1:
            raise SystemExit('This recording could not be found on the map of the first one%s. The two must share '
                             'ground: 10 to 15 m with the same walls in view.'
                             % ('' if best is None else ' (best try: %.0f %% of a 12 m piece on the map, %.2f times better '
                                                        'than the next place)' % (100 * best[1][1], best[1][2])))
        found = best
        say('  found on the first map: its piece %d lies at x %.1f, y %.1f, turned %.0f deg (%.0f %% of it on the map)'
            % (best[0], best[1][0][0], best[1][0][1], math.degrees(best[1][0][2]), 100 * best[1][1]))
        corrs, info = mc.fit(pieces, say=progress, seed=base, start=mc.correction(best[1][0], pieces.node[best[0]]))
    elif position == 'fitted':
        corrs, info = mc.fit(pieces, say=progress)
    else:
        corrs, info = np.zeros((len(pieces.idx), 3)), []
    poses, corr_scan = mc.spread(pieces, corrs)
    hx, hy, sx, sy, r, _ = mc.endpoints(mm, a0, da, poses)
    occ, x0, y0 = mc.occupancy(hx, hy, sx, sy, r)
    placed = [mc.compose(poses[i], np.column_stack([c, np.zeros(len(c))]))[:, :2] for i, c in zip(pieces.idx, pieces.clouds) if len(c)]
    walls = (np.unique(np.floor(np.vstack(placed) / 0.05).astype(np.int64), axis=0) + 0.5) * 0.05 if placed else np.zeros((0, 2))
    fits = [i for i in info if i[0]]
    lines = ['path: wheels + gyro, corrected by fitting %d of %d pieces onto the map (%.0f m driven)'
             % (len(fits), len(info), pieces.s[-1])]
    if found is not None:
        lines = ['path: wheels + gyro, found on the first recording\'s map and fitted onto it: %d of %d pieces (%.0f m driven)'
                 % (len(fits), len(info), pieces.s[-1])]
    elif position != 'fitted':
        lines = ['path: %s, used as it is (%.0f m driven)'
                 % ({'localizer2': 'the position localizer2 gave while driving (/odometry/map)',
                     'file': 'read from ' + str(data.get('path_name', 'a file'))}.get(position, 'wheels + gyro (/odometry/local)'),
                    pieces.s[-1])]
    elif fits:
        lines.append('  corrections: typical %.2f m and %.1f deg, largest %.2f m and %.1f deg; final offset from wheels + gyro '
                     '%.2f m, %.1f deg' % (np.median([i[2] for i in fits]), np.median([abs(i[3]) for i in fits]),
                                           max(i[2] for i in fits), max(abs(i[3]) for i in fits),
                                           math.hypot(*(poses[-1, :2] - odom[-1, :2])), math.degrees(corr_scan[-1, 2])))
    else:
        lines.append('  NO piece fitted: the map is wheels + gyro only (open ground, or too few LiDAR readings)')
    try:
        share, judged = mc.agreement(pieces, poses[pieces.idx])
        lines.append('  revisits: no place was driven twice, so the path cannot be checked against itself' if share is None else
                     '  revisits landing on the first visit\'s walls (within 10 cm): %.0f %%  (%d pieces judged; '
                     'higher = the path hangs together better)' % (100 * share, judged))
    except Exception as e:                                  # (needs scipy)
        lines.append('  revisit check not done: %s' % e)
    return dict(t=ts, odom=odom, poses=poses, lidar=occ, x0=x0, y0=y0, res=0.05, lines=lines, info=info,
                ends=(hx, hy, sx, sy, r), walls=walls)


class Layers:
    """The camera layers, painted from pictures at given car positions."""

    def __init__(self):
        import depth_terrain
        import obstacle_grid
        import terrain_map
        import terrain_profile
        og, tm = settings('obstacle_grid'), settings('terrain_map')
        g = lambda d, k, v: type(v)(d.get(k, v))
        self.obstacles = obstacle_grid.ObstacleGrid(
            size_m=g(og, 'size_m', 100.0), cell=g(og, 'cell', 0.10), min_range=g(og, 'min_range', 0.35),
            max_range=g(og, 'max_range', 4.0), ground_tol=g(og, 'ground_tol', 0.05), ground_slope=g(og, 'ground_slope', 0.03),
            max_height=g(og, 'max_height', 0.60), drop_depth=g(og, 'drop_depth', 0.15), min_points=g(og, 'min_points', 3),
            hit=g(og, 'hit', 0.7), miss=g(og, 'miss', 0.35), occupied_at=g(og, 'occupied_at', 1.5),
            through_miss=g(og, 'through_miss', 0.35), clear_margin=g(og, 'clear_margin', 0.30))
        self.step = g(og, 'decimation', 4)
        self.profiler = terrain_profile.TerrainProfile(max_range=self.obstacles.max_range, ground_bias_deg=g(og, 'ground_bias_deg', 0.0))
        self.profile = depth_terrain.ProfileGrid(size_m=self.obstacles.n * self.obstacles.cell, cell=self.obstacles.cell)
        self.terrain = terrain_map.TerrainMap(
            size_m=g(tm, 'size_m', 100.0), cell=g(tm, 'cell', 0.10), min_range=g(tm, 'min_range', 0.45),
            max_range=g(tm, 'max_range', 3.5), step=g(tm, 'step', 4), min_votes=g(tm, 'min_votes', 2), max_votes=g(tm, 'max_votes', 60))
        self.costs = [g(tm, 'cost_road', 0), g(tm, 'cost_sidewalk', 0), g(tm, 'cost_terrain', 60), g(tm, 'cost_vegetation', 100)]
        self.r_car, self.t_car = mc.camera_on_car()
        self.n_depth = self.n_labels = 0

    def depth(self, pose, depth_mm, k, pitch=0.0):
        fx, fy, cx, cy = k
        pts = mc.depth_points(depth_mm, fx, fy, cx, cy, self.step, self.obstacles.min_range, self.obstacles.max_range + 2.0)
        in_car = pts @ self.r_car.T + self.t_car
        c, s = math.cos(pose[2]), math.sin(pose[2])
        in_map = np.column_stack([pose[0] + c * in_car[:, 0] - s * in_car[:, 1], pose[1] + s * in_car[:, 0] + c * in_car[:, 1], in_car[:, 2]])
        cam = np.array([pose[0] + c * self.t_car[0] - s * self.t_car[1], pose[1] + s * self.t_car[0] + c * self.t_car[1]])
        self.obstacles.update(in_map, cam)
        self.profile.update(self.profiler.classify(in_car, pitch), pose[0], pose[1], pose[2])
        self.n_depth += 1

    def labels(self, pose, labels, k):
        rot, trans = mc.camera_on_map(pose)
        self.terrain.update(labels, k, rot, trans)
        self.n_labels += 1

    def pack_labels(self, pose, payload):
        """Ground cells one terrain picture saw, counted on the car by map_pack.py."""
        xy, layer = payload
        self.n_labels += 1
        if len(xy):
            c, s = math.cos(pose[2]), math.sin(pose[2])
            on_map = np.column_stack([pose[0] + c * xy[:, 0] - s * xy[:, 1], pose[1] + s * xy[:, 0] + c * xy[:, 1]])
            self.terrain.vote(on_map, layer, pose)
        elif self.terrain.origin is None:
            self.terrain.vote(np.zeros((0, 2)), layer, pose)

    def pack_depth(self, pose, p):
        """One depth picture as map_pack.py counted and judged it on the car."""
        c, s = math.cos(pose[2]), math.sin(pose[2])
        on_map = lambda xy: np.column_stack([pose[0] + c * xy[:, 0] - s * xy[:, 1], pose[1] + s * xy[:, 0] + c * xy[:, 1]]) \
            if len(xy) else np.zeros((0, 2))
        cam = np.array([pose[0] + c * self.t_car[0] - s * self.t_car[1], pose[1] + s * self.t_car[0] + c * self.t_car[1]])
        self.obstacles.update_counts(on_map(p['obs_xy']), p['obs_n'], on_map(p['gnd_xy']), p['gnd_n'], p['far'], cam, pose[2])
        self.profile.update(p['fan'], pose[0], pose[1], pose[2])
        self.n_depth += 1

    def results(self):
        out = {}
        for name, got in (('terrain', self.terrain.occupancy(self.costs) if self.n_labels else None),
                          ('depth', self.obstacles.occupancy() if self.n_depth else None),
                          ('profile', self.profile.occupancy() if self.n_depth else None)):
            if got is not None:
                out.update({name: got[0], name + '_res': 0.10, name + '_x0': float(got[1]), name + '_y0': float(got[2])})
        return out


def scaled(k6, width, height):
    """(fx, fy, cx, cy, info width, info height) -> lens values for a picture of this size."""
    fx, fy, cx, cy, w, h = k6
    if w and h and (w != width or h != height):
        sx, sy = width / w, height / h
        fx, cx, fy, cy = fx * sx, cx * sx, fy * sy, cy * sy
    return fx, fy, cx, cy


def frames_from_sample(path):
    """Pictures out of a depth_sample.py file -> ('depth' | 'labels', seconds, picture, lens)."""
    d = np.load(path)
    k, lk = d['k'], d['labels_k']
    for i, t in enumerate(d['t']):
        yield 'depth', float(t), d['depth'][i], scaled(k, d['depth'].shape[2], d['depth'].shape[1])
        if np.isfinite(d['labels_dt'][i]) and lk[0] > 0:
            yield 'labels', float(t), d['labels'][i], scaled(lk, d['labels'].shape[2], d['labels'].shape[1])


def frames_from_recording(bag, time0, depth_every=2, say=print):
    import rosbag2_py
    import yaml
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    import depth_sample
    with open(os.path.join(bag, 'metadata.yaml')) as f:
        meta = yaml.safe_load(f)['rosbag2_bagfile_information']
    have = {t['topic_metadata']['name']: (t['topic_metadata']['type'], t['message_count'])
            for t in meta['topics_with_message_count'] if t['message_count']}
    topics = [t for t in (DEPTH, DEPTH_INFO, LABELS, LABELS_INFO) if t in have]
    for need, why in ((DEPTH, 'no depth layers'), (LABELS, 'no terrain layer')):
        if need not in have:
            say('  LOOK: the recording has no %s: %s.' % (need, why))
    if not topics:
        return
    cls = {t: get_message(have[t][0]) for t in topics}
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id=meta.get('storage_identifier', 'mcap')),
                rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr'))
    reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
    k = {DEPTH: None, LABELS: None}
    seen = {DEPTH: 0, LABELS: 0}
    total = have.get(DEPTH, (0, 0))[1] + have.get(LABELS, (0, 0))[1]
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic in (DEPTH_INFO, LABELS_INFO):
            which = DEPTH if topic == DEPTH_INFO else LABELS
            if k[which] is None:
                m = deserialize_message(data, cls[topic])
                k[which] = (m.k[0], m.k[4], m.k[2], m.k[5], m.width, m.height)
            continue
        seen[topic] += 1
        if (seen[DEPTH] + seen[LABELS]) % 1000 == 0:
            say('  camera pictures: %d of %d' % (seen[DEPTH] + seen[LABELS], total))
        if k[topic] is None or (topic == DEPTH and seen[topic] % max(1, depth_every)):
            continue
        m = deserialize_message(data, cls[topic])
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9 - time0
        if topic == DEPTH:
            yield 'depth', t, depth_sample.depth_mm(m), scaled(k[topic], m.width, m.height)
        else:
            lab = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width]
            yield 'labels', t, lab, scaled(k[topic], m.width, m.height)


def build(data, frames, folder, say=print, position='fitted', more=()):
    """-> the lines of info.txt. more: further recordings to merge in, each (data, frames, what to call it)."""
    t0 = time.time()
    say('1. The path and the LiDAR map')
    pm = path_and_map(data, say, position)
    say('   done in %.0f s' % (time.time() - t0))
    runs = [(pm, data, frames, 'the first recording')]
    for d2, f2, label in more:                              # each further recording is laid onto all before it
        t1 = time.time()
        say('1. The path of %s' % label)
        base = np.vstack([r[0]['walls'] for r in runs])
        runs.append((path_and_map(d2, say, 'fitted', base=base), d2, f2, label))
        say('   done in %.0f s' % (time.time() - t1))
    if more:
        ends = [np.concatenate([r[0]['ends'][i] for r in runs]) for i in range(5)]
        pm['lidar'], pm['x0'], pm['y0'] = mc.occupancy(*ends)
    extra, notes = {}, []
    if any(r[2] is not None for r in runs):
        say('2. The camera layers')
        layers = Layers()
        for pm_i, d_i, frames_i, label in runs:
            if frames_i is None:
                continue
            t1, n0 = time.time(), (layers.n_depth, layers.n_labels)
            pitch = d_i.get('pitch', np.zeros((0, 0)))       # the car's pitch while driving (/car/pitch_deg)
            has_pitch = len(pitch) > 10
            for frame in frames_i:
                kind, t = frame[0], frame[1]
                if t < pm_i['t'][0] or t > pm_i['t'][-1]:
                    continue
                pose = mc.interp_pose(np.array([t]), pm_i['t'], pm_i['poses'][:, 0], pm_i['poses'][:, 1], pm_i['poses'][:, 2])[0]
                if kind.startswith('pack_'):
                    getattr(layers, kind)(pose, frame[2])
                elif kind == 'depth':
                    layers.depth(pose, frame[2], frame[3], float(np.radians(np.interp(t, pitch[:, 0], pitch[:, 1]))) if has_pitch else 0.0)
                else:
                    layers.labels(pose, frame[2], frame[3])
            nd, nl = layers.n_depth - n0[0], layers.n_labels - n0[1]
            notes.append('camera layers%s: %d depth pictures and %d label pictures painted on the corrected path'
                         % (' of ' + label if more else '', nd, nl))
            if nd and not d_i.get('pack_version'):
                notes.append('  ramps: judged against level with the car\'s recorded pitch' if has_pitch else
                             '  ramps: NO /car/pitch_deg in the recording, so a ramp shows only where the car saw it from flat '
                             'ground (it reads flat while the car is on it). Record with attitude on.')
            say('   %s: %d depth and %d label pictures in %.0f s' % (label, nd, nl, time.time() - t1))
        extra = layers.results()
    say('3. Saving')
    lines = map_save.write(folder, pm['lidar'], pm['res'], pm['x0'], pm['y0'], **extra)
    for n, (pm_i, _, _, label) in enumerate(runs):
        with open(os.path.join(folder, 'path.csv' if n == 0 else 'path_%d.csv' % (n + 1)), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['t_s', 'odom_x', 'odom_y', 'odom_yaw_deg', 'map_x', 'map_y', 'map_yaw_deg'])
            for t, o, p in zip(pm_i['t'], pm_i['odom'], pm_i['poses']):
                w.writerow(['%.3f' % t, '%.4f' % o[0], '%.4f' % o[1], '%.2f' % math.degrees(o[2]),
                            '%.4f' % p[0], '%.4f' % p[1], '%.2f' % math.degrees(p[2])])
    body = []
    for pm_i, _, _, label in runs:
        body += (['MERGED IN: ' + label] if label != 'the first recording' else (['FIRST: ' + label] if more else [])) + pm_i['lines']
    lines = lines[:-1] + body + notes + ['built by map_make.py (position first, no SLAM)%s' % (
        '; %d recordings in one map' % len(runs) if more else ''), lines[-1] + ', path.csv']
    with open(os.path.join(folder, 'info.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return lines


BAGS = '/home/projects/bags'


def source(arg, no_layers, depth_every, say=print):
    """A further recording to merge in: a recording's folder, its name in /home/projects/bags, or a map pack (.npz)."""
    if arg.endswith('.npz'):
        import map_pack
        d = np.load(arg)
        data = {k: d[k] for k in d.files}
        frames = map_pack.frames(data) if 'pack_version' in data and not no_layers else None
        return data, frames, os.path.basename(os.path.dirname(os.path.abspath(arg))) or arg
    import scan_export
    bag = os.path.abspath(arg.rstrip('/')) if os.path.exists(os.path.join(arg, 'metadata.yaml')) else os.path.join(BAGS, arg)
    if not os.path.exists(os.path.join(bag, 'metadata.yaml')):
        sys.exit('No recording at %s (for --with).' % arg)
    say('0. Reading the scans and the motion of %s' % bag)
    data = scan_export.pack(scan_export.read(bag))
    return data, (None if no_layers else frames_from_recording(bag, float(data['time0']), depth_every)), os.path.basename(bag)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('recording', nargs='?')
    ap.add_argument('name')
    ap.add_argument('--no-layers', action='store_true')
    ap.add_argument('--depth-every', type=int, default=2)
    ap.add_argument('--position', choices=('fitted', 'localizer2', 'wheels'), default='fitted')
    ap.add_argument('--path', default='', help='use the path in this file (a replay\'s trajectory.csv, or a path.csv)')
    ap.add_argument('--with', dest='more', action='append', default=[],
                    help='another recording (folder, name, or a pack .npz) to merge into the same map; may be repeated')
    ap.add_argument('--scans', default='')
    ap.add_argument('--pack', default='', help='build from this map pack (map_pack.py) instead of a recording')
    ap.add_argument('--full', action='store_true', help='read the recording even if a map pack exists')
    ap.add_argument('--sample', default='')
    ap.add_argument('--dir', default=map_save.DEFAULT_DIR)
    a = ap.parse_args(argv)
    if not a.name.replace('_', '').replace('-', '').isalnum():
        sys.exit('The name may hold letters, digits, - and _ only.')
    if not a.pack and not a.scans and not a.full and not a.recording and \
            os.path.exists(os.path.join(a.dir, a.name, 'pack.npz')):
        a.pack = os.path.join(a.dir, a.name, 'pack.npz')    # map_make.py <name> after map mode: the fast way
    if not a.scans and not a.pack and not a.recording:      # map_make.py <name> --full: the recording map mode made
        a.recording = os.path.join(BAGS, a.name)
        if not os.path.exists(os.path.join(a.recording, 'metadata.yaml')):
            sys.exit('No recording called %s in /home/projects/bags. Give the recording and a name: '
                     'map_make.py <recording> <name>' % a.name)
    folder = os.path.join(a.dir, a.name)
    t0 = time.time()
    if a.pack:
        import map_pack
        d = np.load(a.pack)
        data = {k: d[k] for k in d.files}
        frames = None if a.no_layers else map_pack.frames(data)
        print('Building map "%s" from the map pack %s (%.0f MB)' % (a.name, a.pack, os.path.getsize(a.pack) / 1e6))
    elif a.scans:
        d = np.load(a.scans)
        data = {k: d[k] for k in d.files}
        frames = frames_from_sample(a.sample) if a.sample and not a.no_layers else None
        print('Building map "%s" from the file %s' % (a.name, a.scans))
    else:
        import scan_export
        bag = os.path.abspath(a.recording.rstrip('/'))
        if not os.path.exists(os.path.join(bag, 'metadata.yaml')):          # a bare name: the recording in /home/projects/bags (v56)
            named = os.path.join(BAGS, a.recording.rstrip('/'))
            if not os.path.exists(os.path.join(named, 'metadata.yaml')):
                sys.exit('No recording at %s or %s (a folder made by ros2 bag record).' % (bag, named))
            bag = named
        print('Building map "%s" from %s' % (a.name, bag))
        print('0. Reading the scans and the motion')
        rows = scan_export.read(bag)
        data = scan_export.pack(rows)
        frames = None if a.no_layers else frames_from_recording(bag, float(data['time0']), a.depth_every)
    if a.path:
        if not os.path.exists(a.path):
            sys.exit('No file %s' % a.path)
        data['path'], data['path_name'] = path_from_file(a.path, float(data.get('time0', 0.0))), a.path
    more = [source(m, a.no_layers, a.depth_every) for m in a.more]
    lines = build(data, frames, folder, position='file' if a.path else a.position, more=more)
    print('\n'.join(['', 'MAP SAVED in ' + folder] + ['  ' + l for l in lines]))
    print('Took %.0f s.' % (time.time() - t0))
    return 0


if __name__ == '__main__':
    sys.exit(main())
