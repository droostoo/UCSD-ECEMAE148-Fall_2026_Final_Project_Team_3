#!/usr/bin/env python3
"""
map_core.py - building a map position first. numpy and OpenCV, no ROS.                (new in v48)

The car's path comes from wheels + gyro (/odometry/local). The drive is cut into overlapping
pieces (every 4 m, the LiDAR points seen within 6 m of driving either side). Each piece is laid
onto the map made by the EARLIER pieces: if it fits clearly, the path is corrected by the small
shift and turn that makes it fit; if nothing fits (open ground, nothing mapped there yet) the
wheels + gyro path is kept as it is. Then every scan is painted at its corrected place.

Why not SLAM (slam_toolbox): on plaza2 (7 Dec) its heading, taken from one scan at a time, jumped
by several degrees and the plaza's walls came out two and three times. A piece is 12 m of driving:
long enough that a wrong turn of 1 degree shows as 20 cm at its ends.
Checked on ONE recording (plaza2). The first lap is taken as driven: an error there stays.
"""
import math

import numpy as np

try:
    from concurrent.futures import ThreadPoolExecutor
    import os as _os
    POOL = ThreadPoolExecutor(max_workers=min(4, _os.cpu_count() or 1)) if (_os.cpu_count() or 1) > 1 else None
except Exception:                                      # (the fitting then simply runs on one core)
    POOL = None

LASER_X = 0.395                    # LiDAR ahead of the rear axle (fusion.launch.py SENSOR_MOUNTS)
CAMERA = (0.320, 0.0, 0.263, 0.0, 0.176, -0.042)      # x, y, z, yaw, pitch, roll of the camera


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def compose(a, b):
    """Pose a, then b given in a's frame. Arrays (..., 3) of x, y, heading."""
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2])
    return np.stack([a[..., 0] + c * b[..., 0] - s * b[..., 1], a[..., 1] + s * b[..., 0] + c * b[..., 1],
                     a[..., 2] + b[..., 2]], -1)


def into_frame(pose, x, y):
    """Map points seen from a pose -> (n, 2)."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    dx, dy = x - pose[0], y - pose[1]
    return np.column_stack([c * dx + s * dy, -s * dx + c * dy])


def interp_pose(tq, t, x, y, yaw):
    return np.column_stack([np.interp(tq, t, x), np.interp(tq, t, y), np.interp(tq, t, np.unwrap(yaw))])


def endpoints(mm, angle_min, angle_step, poses, max_range=12.0, min_range=0.05):
    """Scans (ranges in mm) at poses -> hit x, hit y, sensor x, sensor y, range, scan number (valid beams only)."""
    r = mm.astype(np.float32) / 1000.0
    yaw = poses[:, 2]
    ang = angle_min[:, None] + angle_step[:, None] * np.arange(mm.shape[1])[None, :] + yaw[:, None]
    sx, sy = poses[:, 0] + LASER_X * np.cos(yaw), poses[:, 1] + LASER_X * np.sin(yaw)
    ok = (r > min_range) & (r < max_range)
    idx = np.nonzero(ok)[0]
    return (sx[:, None] + r * np.cos(ang))[ok], (sy[:, None] + r * np.sin(ang))[ok], sx[idx], sy[idx], r[ok], idx


def occupancy(hx, hy, sx, sy, r, res=0.05, pad=2.0, hit_w=1.0, free_w=0.35):
    """Hits and the rays to them -> (occupancy int8 rows of y: -1 unknown, 0 free, 100 wall; corner x; corner y)."""
    x0, y0 = min(hx.min(), sx.min()) - pad, min(hy.min(), sy.min()) - pad
    w = int(math.ceil((max(hx.max(), sx.max()) + pad - x0) / res))
    h = int(math.ceil((max(hy.max(), sy.max()) + pad - y0) / res))
    cell = lambda px, py: ((py - y0) / res).astype(np.int64) * w + ((px - x0) / res).astype(np.int64)
    hits = np.bincount(cell(hx, hy), minlength=w * h).astype(np.float32)
    frees = np.zeros(w * h, np.float32)
    for a in range(0, len(r), 150000):
        rr = r[a:a + 150000]
        f = (np.arange(int(math.ceil(rr.max() / res)))[None, :] + 0.5) * res
        ok = f < (rr[:, None] - 1.5 * res)
        ux, uy = (hx[a:a + 150000] - sx[a:a + 150000]) / rr, (hy[a:a + 150000] - sy[a:a + 150000]) / rr
        px, py = sx[a:a + 150000, None] + ux[:, None] * f, sy[a:a + 150000, None] + uy[:, None] * f
        frees += np.bincount(cell(px[ok], py[ok]), minlength=w * h)
    occ = np.full(w * h, -1, np.int8)
    occ[(frees > 0) | (hits > 0)] = 0
    occ[(hit_w * hits - free_w * frees > 0.5) & (hits >= 2)] = 100
    return occ.reshape(h, w), float(x0), float(y0)


class Pieces:
    """The drive cut into overlapping pieces, each with the LiDAR points seen around it, in its own frame."""

    def __init__(self, mm, angle_min, angle_step, poses, every=4.0, half=6.0, max_range=10.0, cell=0.05, min_hits=2):
        self.poses, self.every, self.half = poses, every, half
        self.s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(poses[:, 0]), np.diff(poses[:, 1])))])   # metres driven
        self.idx = np.unique(np.searchsorted(self.s, np.arange(0.0, self.s[-1], every)).clip(0, len(poses) - 1))
        self.node = poses[self.idx].copy()
        hx, hy, _, _, _, si = endpoints(mm, angle_min, angle_step, poses, max_range)
        self.clouds = []
        for k, i in enumerate(self.idx):
            m = np.abs(self.s[si] - self.s[i]) <= half
            ij = np.floor(into_frame(self.node[k], hx[m], hy[m]) / cell).astype(np.int64)
            u, cnt = np.unique(ij, axis=0, return_counts=True) if len(ij) else (np.zeros((0, 2), np.int64), np.zeros(0, int))
            self.clouds.append((u[cnt >= min_hits] + 0.5) * cell)


def raster(p, res, half):
    n = int(2 * half / res)
    ij = np.floor((p + half) / res).astype(np.int64)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < n) & (ij[:, 1] >= 0) & (ij[:, 1] < n)
    img = np.zeros((n, n), np.float32)
    img[ij[ok, 1], ij[ok, 0]] = 1.0
    return img, int(img.sum())


def match(ref, cloud, start, win_xy, win_deg, step_deg=1.0, res=0.2, half=24.0):
    """Lay `cloud` onto `ref` (both (n, 2), ref in the frame the start pose is given in).
    -> (pose, score 0..1 = share of the cloud that lands on ref, how many times better than the next best place) or None."""
    import cv2
    J, _ = raster(ref, res, half + win_xy)
    J = cv2.GaussianBlur(J, (0, 0), 1.0)
    J /= max(float(J.max()), 1e-6)
    m = int(round(win_xy / res))
    pts = np.column_stack([cloud, np.zeros(len(cloud))])

    def one(dth):
        q = compose(np.array([start[0], start[1], start[2] + dth]), pts)[:, :2]
        I, n = raster(q, res, half)
        if n < 40:
            return None
        C = cv2.matchTemplate(J, I, cv2.TM_CCORR)             # every shift of the cloud within the window
        _, mx, _, loc = cv2.minMaxLoc(C)
        return (mx / n, dth, loc, C, n)
    angles = np.radians(np.arange(-win_deg, win_deg + 1e-6, step_deg))
    # the turns are tried side by side on the computer's cores (OpenCV works outside Python's lock): same result
    tried = [r for r in (POOL.map(one, angles) if POOL is not None and len(angles) > 2 else map(one, angles)) if r is not None]
    if not tried:
        return None
    sc, dth, loc, C, n = max(tried, key=lambda t: t[0])
    C2 = C.copy()
    cv2.circle(C2, loc, int(round(1.0 / res)), 0.0, -1)       # the next best place: over 1 m or 4 degrees away
    other = max([float(C2.max()) / n] + [t[0] for t in tried if abs(t[1] - dth) > math.radians(4.0)])
    pose = np.array([start[0] + (loc[0] - m) * res, start[1] + (loc[1] - m) * res, start[2] + dth])
    return pose, float(sc), float(min(sc / other, 9.99) if other > 1e-6 else 9.99)


def apply(corr, pose):
    """corr = (tx, ty, turn) taking wheels + gyro positions onto the map."""
    c, s = math.cos(corr[2]), math.sin(corr[2])
    return np.array([corr[0] + c * pose[0] - s * pose[1], corr[1] + s * pose[0] + c * pose[1], pose[2] + corr[2]])


def correction(map_pose, odom_pose):
    th = map_pose[2] - odom_pose[2]
    c, s = math.cos(th), math.sin(th)
    return np.array([map_pose[0] - (c * odom_pose[0] - s * odom_pose[1]), map_pose[1] - (s * odom_pose[0] + c * odom_pose[1]), th])


def locate(ref, cloud, res=0.2, step_deg=2.0):
    """Where on a map (`ref`, wall points (n, 2)) does a piece (`cloud`, in its own frame) lie, knowing nothing?
    Every turn in steps of step_deg, every place on the map. -> (pose of the piece's frame on the map, score
    0..1, how many times better than the next best turn over 10 degrees away) or None."""
    import cv2
    if len(ref) < 100 or len(cloud) < 100:
        return None
    reach = float(np.abs(cloud).max()) + 1.0
    x0, y0 = ref[:, 0].min() - reach, ref[:, 1].min() - reach
    w, h = int((ref[:, 0].max() + reach - x0) / res) + 1, int((ref[:, 1].max() + reach - y0) / res) + 1
    J = np.zeros((h, w), np.float32)
    J[((ref[:, 1] - y0) / res).astype(int), ((ref[:, 0] - x0) / res).astype(int)] = 1.0
    J = cv2.GaussianBlur(J, (0, 0), 1.0)
    J /= max(float(J.max()), 1e-6)
    n = int(2 * reach / res)

    def one(th):
        c, s = math.cos(th), math.sin(th)
        q = np.column_stack([c * cloud[:, 0] - s * cloud[:, 1], s * cloud[:, 0] + c * cloud[:, 1]])
        I, m = raster(q, res, reach)
        if m < 40 or I.shape[0] > J.shape[0] or I.shape[1] > J.shape[1]:
            return None
        C = cv2.matchTemplate(J, I, cv2.TM_CCORR)
        _, mx, _, loc = cv2.minMaxLoc(C)
        return (mx / m, th, loc)
    angles = np.radians(np.arange(0.0, 360.0, step_deg))
    tried = [r for r in (POOL.map(one, angles) if POOL is not None else map(one, angles)) if r is not None]
    if not tried:
        return None
    sc, th, loc = max(tried, key=lambda t: t[0])
    other = max([t[0] for t in tried if abs(wrap(t[1] - th)) > math.radians(10.0)] or [1e-6])
    # the template's own centre (the piece's origin) sits `reach` from its corner
    pose = np.array([x0 + loc[0] * res + reach, y0 + loc[1] * res + reach, th])
    return pose, float(sc), float(min(sc / max(other, 1e-6), 9.99))


def fit(pieces, min_score=0.30, min_distinct=1.12, min_ref=300, near=24.0, say=None, seed=None, start=None):
    """Lay every piece onto the map of the earlier ones. -> (corrections (pieces, 3), list of (fitted, score, shift m, turn deg)).
    seed: wall points (n, 2) of a map that exists already (another recording): every piece may fit onto it too.
    start: the correction (x, y, turn) to begin with, e.g. from locate().
    Afterwards pieces.world holds every piece's points as placed."""
    gap = int(math.ceil(2 * pieces.half / pieces.every)) + 1          # pieces this far apart share no scan
    corr, since, world, corrs, info = (np.zeros(3) if start is None else np.asarray(start, np.float64).copy()), 0.0, [], [], []
    seed = None if seed is None or not len(seed) else np.asarray(seed, np.float64)
    if seed is not None:
        since = 60.0                                                   # the start on that map is only roughly known
    for k in range(len(pieces.idx)):
        guess = apply(corr, pieces.node[k])
        since += pieces.s[pieces.idx[k]] - pieces.s[pieces.idx[k - 1]] if k else 0.0
        fitted, sc, shift, turn = False, 0.0, 0.0, 0.0
        if k >= gap or seed is not None:
            ref = np.vstack(([seed] if seed is not None else []) + (world[:k - gap + 1] if k >= gap else []))
            ref = ref[np.hypot(ref[:, 0] - guess[0], ref[:, 1] - guess[1]) < near]
            if len(ref) >= min_ref and len(pieces.clouds[k]) >= 40:
                local = into_frame(guess, ref[:, 0], ref[:, 1])
                win_xy, win_deg = min(0.5 + 0.04 * since, 7.0), min(2.0 + 0.03 * since, 12.0)   # further since the last fit: look wider
                m = match(local, pieces.clouds[k], np.zeros(3), win_xy, win_deg, 1.0 if win_deg <= 8 else 1.5, half=near)
                if m is not None and m[1] >= min_score and m[2] >= min_distinct:
                    pose, sc = m[0], m[1]
                    fine = match(local, pieces.clouds[k], pose, 0.4, 1.2, 0.2, res=0.05, half=near)
                    if fine is not None and fine[1] >= 0.8 * min_score:
                        pose = fine[0]
                    shift, turn = float(math.hypot(pose[0], pose[1])), float(math.degrees(pose[2]))
                    guess = compose(guess, pose)
                    corr, fitted, since = correction(guess, pieces.node[k]), True, 0.0
                elif m is not None:
                    sc = m[1]
        corrs.append(corr.copy())
        world.append(compose(guess, np.column_stack([pieces.clouds[k], np.zeros(len(pieces.clouds[k]))]))[:, :2])
        info.append((fitted, sc, shift, turn))
        if say:
            say(k, len(pieces.idx), fitted, sc, shift, turn)
    pieces.world = world
    return np.array(corrs), info


def spread(pieces, corrs):
    """The pieces' corrections carried to every scan -> (corrected poses (n, 3), correction at every scan (n, 3))."""
    s_node = pieces.s[pieces.idx]
    th = np.interp(pieces.s, s_node, np.unwrap(corrs[:, 2]))
    tx, ty = np.interp(pieces.s, s_node, corrs[:, 0]), np.interp(pieces.s, s_node, corrs[:, 1])
    p, c, s = pieces.poses, np.cos(th), np.sin(th)
    return (np.column_stack([tx + c * p[:, 0] - s * p[:, 1], ty + s * p[:, 0] + c * p[:, 1], p[:, 2] + th]),
            np.column_stack([tx, ty, th]))


# ------------------------------------------------------------------ the camera on the car
def rot_zyx(yaw, pitch, roll):
    cy, sy, cp, sp, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def camera_on_car(mount=CAMERA):
    """-> (rotation, position) taking points of the picture frame (x right, y down, z forward) into the car's frame."""
    x, y, z, yaw, pitch, roll = mount
    return rot_zyx(yaw, pitch, roll) @ rot_zyx(-math.pi / 2, 0.0, -math.pi / 2), np.array([x, y, z])


def camera_on_map(pose, mount=CAMERA):
    """Car at pose (x, y, heading) -> (rotation, position) taking picture-frame points onto the map."""
    r_car, t_car = camera_on_car(mount)
    r = rot_zyx(pose[2], 0.0, 0.0)
    return r @ r_car, r @ t_car + np.array([pose[0], pose[1], 0.0])


def depth_points(depth_mm, fx, fy, cx, cy, step=4, min_range=0.35, max_range=6.0):
    """Depth picture (uint16 mm) -> (n, 3) points in the picture frame, every `step`-th pixel."""
    d = depth_mm[::step, ::step].astype(np.float32) / 1000.0
    v, u = np.mgrid[0:depth_mm.shape[0]:step, 0:depth_mm.shape[1]:step]
    ok = (d >= min_range) & (d <= max_range)
    z = d[ok]
    return np.stack([(u[ok] - cx) / fx * z, (v[ok] - cy) / fy * z, z], axis=1)


# ------------------------------------------------------------------ the same fitting, live          (new in v49)
class LiveFit:
    """The fitting as localizer2's LiDAR input: fed scans and the wheels + gyro position as they arrive.

    Every `every` metres driven it takes a snapshot of the last `back` metres of scans (placed by wheels
    + gyro, which do not jump) and lays it onto the pieces placed before. A clear fit gives the car's
    position on the map at the end of the snapshot; no clear fit gives nothing. Each snapshot is then
    kept as part of the map: where it fitted, or where localizer2 said the car was.
    Only the past is used, so it can run while driving. Plain numpy + OpenCV, no ROS."""

    def __init__(self, every=4.0, back=12.0, max_range=10.0, cell=0.05, min_hits=2, min_score=0.30,
                 min_distinct=1.12, min_ref=300, near=24.0, keep_s=120.0):
        self.every, self.back, self.max_range, self.cell, self.min_hits = every, back, max_range, cell, min_hits
        self.min_score, self.min_distinct, self.min_ref, self.near, self.keep_s = min_score, min_distinct, min_ref, near, keep_s
        self.odom = []                     # (t, x, y, heading unwrapped, metres driven)
        self.scans = []                    # (t, ranges in metres, first angle, angle step)
        self.last_s = None                 # metres driven at the last snapshot
        self.since = 0.0                   # metres driven since the last fit
        self.pieces = []                   # (metres driven, x, y of the car on the map, points on the map (n, 2) float32)
        self.tried = self.fitted = 0
        self.last_fit_s = None             # metres driven at the last snapshot handed to fit()
        self.seeded = False
        # operation mode, before the car knows where it is on the saved map (v56):
        self.lost = False                  # True from seed() until found by driving or placed by a click
        self.candidate = None              # (pose on the map, odom pose) of the last clear whole-map search
        self.search_every, self.search_back = 4.0, 8.0     # m: a whole-map search every 4 m, of the last 8 m
        self.agree_m, self.agree_deg = 0.5, 3.0            # two searches must agree this well, carried by wheels + gyro
        self.searches = 0
        self.widen = None                  # (m, deg) search window for the first fit after being found
        self.found_by = None               # 'driving' or 'click'
        self.lost_after = 50.0             # m driven with no snapshot fitting onto the saved map -> LOST again (v65: 20;
                                           # v70: 50, since 20 m stopped the car on a stretch where wheels + gyro were still good)
        self.relost = 0
        # v70: where to look when lost, if anything is known: (x, y, radius m) on the map, e.g. a GPS fix through
        # the map's GPS anchor (lidar_fit.py sets it). None = the whole map.
        self.hint = None
        self.hint_misses = 0               # bounded searches in a row with nothing clear: after 5, one search of the whole map
        self.strict_score, self.strict_distinct = 0.50, 1.30    # a single STANDING search must be this clear to count

    def seed(self, points, first_window_m=3.0, first_window_deg=10.0):
        """Operation mode: the walls of a SAVED map (n, 2) become what every snapshot is fitted onto, so the
        position found is a position on that map.
        v56: the car starts LOST, wherever it stands. Every 4 m driven, the last 8 m of scans are searched for
        over the WHOLE map (every place, every turn); when two searches 4 m apart agree, carried one to the
        other by wheels + gyro, the car is found. Or place() it from a click. (first_window_*: no longer used.)
        Tried on plaza2's drive searched for on plaza5's map, starting at 143 places: found after a median
        8 m driven (90 % within 22 m, 136 of 143 within 36 m); never more than 0.64 m and 3.8 deg off, which
        the next snapshot's fit corrects."""
        self.pieces.append((-1e18, None, None, np.asarray(points, np.float32)))
        self.first = (float(first_window_m), float(first_window_deg))
        self.seeded = True
        self.lost = True

    def add_odom(self, t, x, y, yaw):
        if self.odom and t <= self.odom[-1][0]:
            return
        if self.odom:
            p = self.odom[-1]
            yaw = p[3] + float(wrap(yaw - p[3]))
            s = p[4] + math.hypot(x - p[1], y - p[2])
        else:
            s = 0.0
        self.odom.append((t, x, y, yaw, s))
        while len(self.odom) > 2 and t - self.odom[0][0] > self.keep_s and s - self.odom[1][4] > self.back + 2.0:
            self.odom.pop(0)

    def add_scan(self, t, ranges, angle_min, angle_step):
        self.scans.append((t, np.asarray(ranges, np.float32), float(angle_min), float(angle_step)))
        while self.scans and self.odom and self.scans[0][0] < self.odom[0][0]:
            self.scans.pop(0)

    def driven(self):
        return self.odom[-1][4] if self.odom else 0.0

    def due(self):
        s = self.driven()
        if self.lost:
            return bool(self.odom) and s >= self.search_every and (self.last_s is None or s - self.last_s >= self.search_every)
        return bool(self.odom) and s >= self.back and (self.last_s is None or s - self.last_s >= self.every)

    def snapshot(self, seconds=None):
        """-> dict(t, s, odom pose at the end (3,), cloud (n, 2) in the frame of that pose) or None.
        seconds: the scans of the last few seconds instead (the car standing: for place()); due() is not moved on."""
        if not self.odom:
            return None
        o = np.array(self.odom)
        t_end, s_end = o[-1, 0], o[-1, 4]
        back = min(self.search_back, s_end) if self.lost else self.back
        if seconds is None:
            self.last_s = s_end
        use = [sc for sc in self.scans if o[0, 0] <= sc[0] <= t_end + 0.2]
        if not use:
            return None
        ts = np.minimum(np.array([sc[0] for sc in use]), t_end)
        keep = ts >= t_end - seconds if seconds is not None else np.interp(ts, o[:, 0], o[:, 4]) >= s_end - back
        if not keep.any():
            return None
        use = [sc for sc, k in zip(use, keep) if k]
        ts = ts[keep]
        width = max(len(sc[1]) for sc in use)
        r = np.zeros((len(use), width), np.float32)
        for i, sc in enumerate(use):
            r[i, :len(sc[1])] = sc[1]
        r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
        mm = np.clip(np.round(r * 1000.0), 0, 65535).astype(np.uint16)
        poses = np.column_stack([np.interp(ts, o[:, 0], o[:, i]) for i in (1, 2, 3)])
        hx, hy, _, _, _, _ = endpoints(mm, np.array([sc[2] for sc in use], np.float32),
                                       np.array([sc[3] for sc in use], np.float32), poses, self.max_range)
        end = o[-1, 1:4].copy()
        ij = np.floor(into_frame(end, hx, hy) / self.cell).astype(np.int64)
        if len(ij):
            u, cnt = np.unique(ij, axis=0, return_counts=True)
            cloud = (u[cnt >= self.min_hits] + 0.5) * self.cell
        else:
            cloud = np.zeros((0, 2))
        return dict(t=float(t_end), s=float(s_end), odom=end, cloud=cloud)

    def fit(self, snap, map_from_odom=(0.0, 0.0, 0.0)):
        """Lay a snapshot onto the earlier pieces. map_from_odom: localizer2's present map <- odom correction.
        -> dict(fitted, pose (where the car was at the end of the snapshot, on the map), correction, score, shift, turn)"""
        corr = np.asarray(map_from_odom, np.float64)
        guess = apply(corr, snap['odom'])
        if self.last_fit_s is not None:
            self.since += snap['s'] - self.last_fit_s
        self.last_fit_s = snap['s']
        out = dict(fitted=False, pose=guess, correction=corr, score=0.0, shift=0.0, turn=0.0, t=snap['t'], found=False)
        if self.seeded and not self.lost and self.since >= self.lost_after:
            # v65: on the car (8 Dec) the position wandered off the saved map after some RC driving. With no fit
            # for lost_after metres the position cannot be trusted: search the whole map again.
            self.lost, self.candidate, self.found_by = True, None, None
            self.relost += 1
            out['relost'] = True
        if self.lost:
            return self.search(snap, out)
        out['why'] = 'too few LiDAR points in the snapshot (%d)' % len(snap['cloud'])
        old = [p for p in self.pieces if p[0] <= snap['s'] - self.back - self.every + 1e-6
               and (p[1] is None or math.hypot(p[1] - guess[0], p[2] - guess[1]) < self.near + self.back)]
        cloud = snap['cloud']
        if old and len(cloud) >= 40:
            ref = np.vstack([p[3] for p in old]).astype(np.float64)
            ref = ref[np.hypot(ref[:, 0] - guess[0], ref[:, 1] - guess[1]) < self.near]
            out['why'] = 'too little of the map within %.0f m (%d wall points)' % (self.near, len(ref))
            if len(ref) >= self.min_ref:
                self.tried += 1
                local = into_frame(guess, ref[:, 0], ref[:, 1])
                win_xy, win_deg = min(0.5 + 0.04 * self.since, 7.0), min(2.0 + 0.03 * self.since, 12.0)
                if self.widen is not None:                # the first fit after being found or placed
                    win_xy, win_deg = max(win_xy, self.widen[0]), max(win_deg, self.widen[1])
                m = match(local, cloud, np.zeros(3), win_xy, win_deg, 1.0 if win_deg <= 8 else 1.5, half=self.near)
                if m is not None:
                    out['score'] = m[1]
                    out['why'] = ('%.0f %% of the snapshot lands on the map (needs %.0f), %.2f times better than the next place '
                                  '(needs %.2f); looked %.1f m and %.0f deg around' % (100 * m[1], 100 * self.min_score, m[2],
                                                                                    self.min_distinct, win_xy, win_deg))
                    if m[1] >= self.min_score and m[2] >= self.min_distinct:
                        pose = m[0]
                        fine = match(local, cloud, pose, 0.4, 1.2, 0.2, res=0.05, half=self.near)
                        if fine is not None and fine[1] >= 0.8 * self.min_score:
                            pose = fine[0]
                        out.update(fitted=True, pose=compose(guess, pose), shift=float(math.hypot(pose[0], pose[1])),
                                   turn=float(math.degrees(pose[2])))
                        out['correction'] = correction(out['pose'], snap['odom'])
                        self.since = 0.0
                        self.fitted += 1
                        self.widen = None
        placed = out['pose']
        pts = compose(placed, np.column_stack([cloud, np.zeros(len(cloud))]))[:, :2] if len(cloud) else np.zeros((0, 2))
        if not (self.seeded and not out['fitted']):       # on a saved map, only what fitted is added to it
            self.pieces.append((snap['s'], float(placed[0]), float(placed[1]), pts.astype(np.float32)))
        return out

    def walls_near(self, xy, reach):
        w = self.pieces[0][3].astype(np.float64)
        return w[np.hypot(w[:, 0] - xy[0], w[:, 1] - xy[1]) < reach]

    def look(self, cloud):
        """Where on the saved map the cloud lies: within self.hint's circle (every turn) if there is one, else
        anywhere. -> (pose, score, distinctness, how) or None."""
        walls = self.pieces[0][3].astype(np.float64)
        hint = self.hint if self.hint_misses < 5 else None
        if self.hint is not None and hint is None:
            self.hint_misses = 0                            # this once the whole map; the circle again next time
        if hint is not None:
            reach = float(np.abs(cloud).max()) + 1.0 if len(cloud) else 0.0
            walls = walls[np.hypot(walls[:, 0] - hint[0], walls[:, 1] - hint[1]) < hint[2] + reach]
        r = locate(walls, cloud)
        if r is None:
            return None
        pose = r[0]
        ref = self.walls_near(pose, self.near)
        if len(ref) >= self.min_ref:
            fine = match(into_frame(pose, ref[:, 0], ref[:, 1]), cloud, np.zeros(3), 0.4, 2.0, 0.25, res=0.05, half=self.near)
            if fine is not None and fine[1] >= 0.8 * r[1]:
                pose = compose(pose, fine[0][None])[0]
        if hint is not None and math.hypot(pose[0] - hint[0], pose[1] - hint[1]) > hint[2]:
            return None                                     # the best place is outside the circle: nothing clear in it
        return pose, r[1], r[2], ('within %.0f m of x %.1f, y %.1f' % (hint[2], hint[0], hint[1]) if hint is not None else 'whole map')

    def search(self, snap, out):
        """LOST on a saved map: look for the snapshot (in the hint's circle, or over the whole map); found when two
        searches agree, carried one to the other by wheels + gyro."""
        cloud = snap['cloud']
        self.searches += 1
        if len(cloud) < 100:
            self.candidate = None
            return out
        got = self.look(cloud)
        if got is None:
            self.candidate = None
            self.hint_misses += 1
            return out
        pose, score, distinct, out['how'] = got
        out.update(score=score, candidate=pose)
        clear = score >= self.min_score and distinct >= self.min_distinct
        self.hint_misses = 0 if clear else self.hint_misses + 1
        prev, self.candidate = self.candidate, ((pose, snap['odom'].copy()) if clear else None)
        if self.candidate is None or prev is None:
            return out
        pred = apply(correction(prev[0], prev[1]), snap['odom'])
        if math.hypot(pred[0] - pose[0], pred[1] - pose[1]) >= self.agree_m or abs(float(wrap(pred[2] - pose[2]))) >= math.radians(self.agree_deg):
            return out
        out.update(fitted=True, found=True, pose=pose, correction=correction(pose, snap['odom']))
        self.lost, self.candidate, self.found_by, self.widen = False, None, 'driving', (1.5, 6.0)
        self.since = 0.0
        self.fitted += 1
        pts = compose(pose, np.column_stack([cloud, np.zeros(len(cloud))]))[:, :2]
        self.pieces.append((snap['s'], float(pose[0]), float(pose[1]), pts.astype(np.float32)))
        return out

    def search_standing(self, snap):
        """LOST, the car standing, a GPS circle known (self.hint): one look at the last second's 360-degree view.
        One look cannot be checked against a second one from elsewhere, so it must be much clearer than a driving
        search (strict_score, strict_distinct) and inside the circle. -> dict like fit()'s, found True or False."""
        out = dict(fitted=False, found=False, score=0.0)
        if not self.lost or self.hint is None or snap is None or len(snap['cloud']) < 150:
            return out
        self.searches += 1
        saved, self.hint_misses = self.hint_misses, 0
        got = self.look(snap['cloud'])
        self.hint_misses = saved
        if got is None:
            return out
        pose, score, distinct, out['how'] = got
        out.update(score=score, distinct=distinct)
        if score < self.strict_score or distinct < self.strict_distinct:
            return out
        out.update(fitted=True, found=True, pose=pose, correction=correction(pose, snap['odom']))
        self.lost, self.candidate, self.found_by, self.widen = False, None, 'GPS + standing LiDAR', (1.5, 6.0)
        self.since = 0.0
        self.fitted += 1
        return out

    def place(self, guess, odom_now, snap=None, win_xy=2.5, win_deg=25.0):
        """Someone said where the car is (a click in Foxglove: x, y, heading on the map). The LiDAR's view of
        the last second, if it fits clearly within win_xy / win_deg of the click, refines it; otherwise the
        click is taken as it is. Either way the car counts as found. -> dict(pose, correction, refined, score)"""
        guess = np.asarray(guess, np.float64)
        odom_now = np.asarray(odom_now, np.float64)
        out = dict(pose=guess, refined=False, score=0.0, odom=odom_now)
        if snap is not None and self.seeded and len(snap['cloud']) >= 100:
            ref = self.walls_near(guess, self.near)
            if len(ref) >= self.min_ref:
                local = into_frame(guess, ref[:, 0], ref[:, 1])
                m = match(local, snap['cloud'], np.zeros(3), win_xy, win_deg, 1.5, half=self.near)
                if m is not None:
                    out['score'] = m[1]
                    if m[1] >= self.min_score and m[2] >= self.min_distinct:
                        p = m[0]
                        fine = match(local, snap['cloud'], p, 0.4, 1.5, 0.25, res=0.05, half=self.near)
                        if fine is not None and fine[1] >= 0.8 * m[1]:
                            p = fine[0]
                        out.update(pose=compose(guess, p[None])[0], refined=True, odom=snap['odom'])
        out['correction'] = correction(out['pose'], out['odom'])
        self.lost, self.candidate, self.found_by = False, None, 'click'
        self.widen = (1.5, 6.0) if out['refined'] else (3.0, 12.0)
        self.since = 0.0
        return out

    def walls(self, res=0.10, min_points=2):
        """-> (grid int8 rows of y: 100 where the pieces put a wall, -1 elsewhere; corner x; corner y) or None."""
        if not self.pieces:
            return None
        pts = np.vstack([p[3] for p in self.pieces if len(p[3])]) if any(len(p[3]) for p in self.pieces) else None
        if pts is None:
            return None
        x0, y0 = float(pts[:, 0].min()) - 1.0, float(pts[:, 1].min()) - 1.0
        w = int((pts[:, 0].max() + 1.0 - x0) / res) + 1
        h = int((pts[:, 1].max() + 1.0 - y0) / res) + 1
        n = np.bincount(((pts[:, 1] - y0) / res).astype(np.int64) * w + ((pts[:, 0] - x0) / res).astype(np.int64), minlength=w * h)
        g = np.full(w * h, -1, np.int8)
        g[n >= min_points] = 100
        return g.reshape(h, w), x0, y0


def agreement(pieces, poses_of_pieces, tol=0.10, reach=14.0):
    """One number for how well a path hangs together: of the LiDAR points a 12 m piece sees in places that
    earlier pieces already covered, the share that lands within `tol` of what those saw. 1.0 = every revisit
    lands on the first visit's walls. -> (share, pieces judged) or (None, 0) when nothing was revisited."""
    from scipy.spatial import cKDTree
    gap = int(math.ceil(2 * pieces.half / pieces.every)) + 1
    world = [compose(poses_of_pieces[k], np.column_stack([c, np.zeros(len(c))]))[:, :2] for k, c in enumerate(pieces.clouds)]
    hit = seen = judged = 0
    for k in range(gap, len(world)):
        ref = np.vstack(world[:k - gap + 1])
        ref = ref[np.hypot(ref[:, 0] - poses_of_pieces[k][0], ref[:, 1] - poses_of_pieces[k][1]) < reach]
        if len(ref) < 300 or not len(world[k]):
            continue
        near = cKDTree(ref).query(world[k], distance_upper_bound=0.6)[0]
        known = np.isfinite(near)
        if known.sum() < 100:
            continue
        hit, seen, judged = hit + int((near[known] < tol).sum()), seen + int(known.sum()), judged + 1
    return (hit / seen, judged) if seen else (None, 0)
