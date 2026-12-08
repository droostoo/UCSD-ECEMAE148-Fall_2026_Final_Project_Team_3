#!/usr/bin/env python3
"""
nav_core.py - the navigator's thinking, with no ROS in it (numpy + scipy only).

From a cost map to motor inputs, in four steps:

  1. route()        the quickest way across the map, cell by cell. Cost = TIME: every cell has a
                    speed the car may do there (pavement fast, grass slow, 0 = blocked), so a
                    longer way round on pavement can beat a short cut over grass.
  2. widen()        the route is pulled into wide arcs inside the free space (the racing line):
                    a wider turn can be taken faster. Several versions are made, from "shortest"
                    to "widest", and ...
  3. speed_plan()   ... each gets the fastest speed the car can hold at every point: limited by
                    the ground, by grip in the turn (v2 / radius), by how close the walls are,
                    and by how hard the car can accelerate and brake. The version with the
                    shortest total time wins. So "widest" is not assumed to be best: it is
                    measured against the others.
  4. Follower       pure pursuit: aims at a point on the path a little ahead (further ahead when
                    faster) and gives a steering angle and a speed. It brakes for anything in its
                    way that is not on the map. to_vesc() turns speed and steering into the motor
                    ERPM and servo position with the car's calibration.

Map convention: speed[ix, iy] in m/s, cell size in metres, cell (0, 0) at x = 0, y = 0.
Every number in Car is a first estimate until measured on the car.
"""
import heapq
import math

import numpy as np
from scipy import ndimage
from scipy.interpolate import splev, splprep
from scipy.optimize import lsq_linear


class Car:
    wheelbase = 0.317          # m (measured)
    max_steer = 0.415          # rad (the TX15 limit in fusion.yaml)
    v_top = 4.0                # m/s
    a_acc = 2.5                # m/s2 - ESTIMATE: measure with the IMU on a straight
    a_brake = 3.5              # m/s2 - ESTIMATE
    a_lat = 3.0                # m/s2 sideways grip used in turns - ESTIMATE (pavement holds more)
    radius = 0.30              # m - half the car's width plus a margin: ESTIMATE until the car is measured
    steer_rate = 5.0           # rad/s the servo can turn the wheels - ESTIMATE
    speed_lag = 0.25           # s the motor takes to reach a new speed - ESTIMATE
    ground_pad = 0.20          # m the route keeps from slower ground it chose not to drive on
    wall_near, wall_far, wall_speed = 0.15, 0.70, 1.0   # this close to a wall (m): wall_speed; beyond wall_far: full speed
    # calibration (config/fusion.yaml, vesc_odom.yaml)
    erpm_gain, erpm_offset = 4179.23, 256.33
    servo_centre, servo_gain = 0.5112, -1.0564
    servo_min, servo_max = 0.05, 0.95
    speed_scale = 1.046        # the car really goes this much faster than the wheels report

    @property
    def min_turn_radius(self):
        return self.wheelbase / math.tan(self.max_steer)


def to_vesc(car, speed, steer):
    """Speed (m/s) and steering angle (rad, left positive) -> (motor ERPM, servo position)."""
    wheel_speed = speed / car.speed_scale
    erpm = car.erpm_gain * wheel_speed + (car.erpm_offset if abs(speed) > 1e-3 else 0.0)
    servo = min(car.servo_max, max(car.servo_min, car.servo_centre + car.servo_gain * steer))
    return erpm, servo


# ---------------------------------------------------------------- the map
class Map:
    """speed: 2D array of the speed allowed in each cell (m/s, 0 = blocked)."""

    def __init__(self, speed, cell, car):
        self.speed, self.cell, self.car = np.asarray(speed, float), float(cell), car
        self.blocked = self.speed <= 0.0
        self.dist = ndimage.distance_transform_edt(~self.blocked) * cell     # m to the nearest blocked cell
        self.gx, self.gy = np.gradient(self.dist, cell)
        size = max(1, int(round(2 * car.radius / cell)))
        self.speed_under_car = ndimage.minimum_filter(self.speed, size=size)  # the slowest ground the car is on
        pad = max(1, int(round(2 * (car.radius + car.ground_pad) / cell)))
        self.speed_route = ndimage.minimum_filter(self.speed, size=pad)       # the same with a little room to spare: used for routing
        slow = 1.0 / np.maximum(ndimage.gaussian_filter(np.where(self.blocked, 0.3, self.speed), 3), 0.3)
        self.tx, self.ty = np.gradient(slow, cell)                           # which way the ground gets slower

    def at(self, field, xy):
        """Value of a field at points in metres (between-cell values blended)."""
        xy = np.atleast_2d(xy)
        # blended by hand (v67): the same values as scipy's map_coordinates(order=1, mode='nearest'), at a third
        # of the time for the few points asked for at once here, and it is asked tens of thousands of times
        nx, ny = field.shape
        x = np.clip(xy[:, 0] / self.cell - 0.5, 0.0, nx - 1.0)
        y = np.clip(xy[:, 1] / self.cell - 0.5, 0.0, ny - 1.0)
        i = np.minimum(x.astype(np.intp), nx - 2)
        j = np.minimum(y.astype(np.intp), ny - 2)
        fx, fy = x - i, y - j
        return ((field[i, j] * (1 - fx) + field[i + 1, j] * fx) * (1 - fy) +
                (field[i, j + 1] * (1 - fx) + field[i + 1, j + 1] * fx) * fy)

    def clearance(self, xy):
        """Metres between the car's edge and the nearest blocked cell (negative = touching)."""
        return self.at(self.dist, xy) - self.car.radius


def route(m, start, goal, grid=0.2, clear_full=1.0):
    """Quickest cell-by-cell way from start to goal (metres). -> points (n, 2) or None.
    Planned on a coarser grid for speed. Close to walls counts as slower, so it keeps off them."""
    k = max(1, int(round(grid / m.cell)))
    nx, ny = m.speed.shape[0] // k, m.speed.shape[1] // k
    cut = lambda a, f: f(f(a[:nx * k, :ny * k].reshape(nx, k, ny, k), axis=3), axis=1)
    ends = np.asarray([start, goal], dtype=float)
    if (not np.isfinite(ends).all() or (ends < 0).any()
            or (ends >= np.array([nx, ny]) * (m.cell * k)).any()):
        return None
    speed, dist = cut(m.speed_route, np.min), cut(m.dist, np.min)
    ease = np.clip((dist - m.car.radius) / (clear_full - m.car.radius), 0.3, 1.0)
    v = np.minimum(speed, m.car.v_top) * ease
    free = (dist > m.car.radius) & (speed > 0)
    step = grid * (m.cell * k / grid)
    s = (int(start[0] / step), int(start[1] / step))
    g = (int(goal[0] / step), int(goal[1] / step))
    if not (free[s] and free[g]):
        return None
    best = np.full((nx, ny), np.inf)
    came = {}
    best[s] = 0.0
    heap = [(0.0, s)]
    moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142)]
    while heap:
        f, c = heapq.heappop(heap)
        if c == g:
            break
        if f - math.hypot(c[0] - g[0], c[1] - g[1]) * step / m.car.v_top > best[c] + 1e-9:
            continue
        for dx, dy, d in moves:
            n = (c[0] + dx, c[1] + dy)
            if not (0 <= n[0] < nx and 0 <= n[1] < ny) or not free[n]:
                continue
            if dx and dy and not (free[c[0] + dx, c[1]] and free[c[0], c[1] + dy]):
                continue                                   # no squeezing diagonally past a corner
            t = best[c] + d * step / (0.5 * (v[c] + v[n]))
            if t < best[n]:
                best[n] = t
                came[n] = c
                heapq.heappush(heap, (t + math.hypot(n[0] - g[0], n[1] - g[1]) * step / m.car.v_top, n))
    if g not in came and g != s:
        return None
    cells = [g]
    while cells[-1] != s:
        cells.append(came[cells[-1]])
    pts = (np.array(cells[::-1], float) + 0.5) * step
    pts[0], pts[-1] = start, goal
    return pts


def short_route(m, start, goal):
    """Retry local requests at native resolution with the same inflated obstacles.

    Crop only after inflation. Bound the fine search on the Pi and never move
    the start, clear obstacles or accept a long detour as a short preview.
    """
    import copy
    ends = np.asarray([start, goal], float)
    if not np.isfinite(ends).all():
        return None
    direct = np.linalg.norm(ends[1] - ends[0])
    if direct > 5.01 or m.cell >= 0.2:
        return None
    lo = np.maximum(0, np.floor((ends.min(axis=0) - 1.5) / m.cell).astype(int))
    hi = np.minimum(m.speed.shape, np.ceil((ends.max(axis=0) + 1.5) / m.cell).astype(int))
    if np.any(hi <= lo) or np.prod(hi - lo) > 40000:
        return None
    view = copy.copy(m)
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    for field in ('speed', 'speed_route', 'dist'):
        setattr(view, field, getattr(m, field)[box])
    offset = lo * m.cell
    path = route(view, ends[0] - offset, ends[1] - offset, grid=m.cell)
    if path is None or np.linalg.norm(np.diff(path, axis=0), axis=1).sum() > 2 * direct:
        return None
    return path + offset


def resample(pts, ds):
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(2, int(round(s[-1] / ds)) + 1)
    u = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(u, s, pts[:, 0]), np.interp(u, s, pts[:, 1])])


def corridor(m, p, margin, reach, ground, step=0.05):
    """How far each point may move left (+) and right (-) of the line before it is closer than
    `margin` to something, or on slower ground than the route chose there (`ground`, m/s per point).
    -> (left normals, lo, hi)"""
    t = np.gradient(p, axis=0)
    t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-9)[:, None]
    normal = np.column_stack([-t[:, 1], t[:, 0]])
    offs = np.arange(step, reach + 1e-9, step)
    out = []
    half = 0.5 * float(np.median(np.hypot(*np.diff(p, axis=0).T)))
    for sign in (1.0, -1.0):
        q = p[:, None, :] + sign * offs[None, :, None] * normal[:, None, :]
        ok = np.ones((len(p), len(offs)), bool)
        spare = np.repeat(ground, len(offs))
        for along in (-half, 0.0, half):                    # also half a step either way, so the line between
            flat = (q + along * t[:, None, :]).reshape(-1, 2)   # two points cannot clip a corner
            further = flat + sign * 0.1 * np.repeat(normal, len(offs), axis=0)
            ok &= ((m.clearance(flat) >= margin) & (m.at(m.speed_under_car, flat) >= 0.98 * spare) &
                   (m.at(m.speed_under_car, further) >= 0.98 * spare)).reshape(ok.shape)
        out.append(np.cumprod(ok, axis=1).sum(axis=1) * step)
    return normal, -out[1], out[0]


def widen(m, pts, wide=1.0, margin=0.15, ds=0.5, rounds=8, reach=1.0, window=120, pre=None):
    """Move the route sideways inside the free space to make its turns as gentle as possible.
    wide = 1: least total curvature (the racing line: outside, inside, outside).
    wide = 0: shortest line that keeps `margin` from everything.
    Each round solves bounded least-squares problems: the bend at every point is a straight-line
    function of how far each point is moved along its normal. Long routes are done in overlapping
    stretches of `window` points, so the work grows with the length and no faster."""
    p = presmooth(m, pts, ds, margin + 0.1) if pre is None else pre.copy()   # pre: that, done once per margin (v67)
    ref_u, ref_ground = np.linspace(0, 1, len(p)), m.at(m.speed_under_car, p)   # the ground the route chose, start to goal
    w_bend, w_len = (1.0, 0.002) if wide >= 1.0 else ((1.0, 0.25) if wide > 0.0 else (0.10, 1.0))
    wb, wl = math.sqrt(w_bend) / ds ** 2, math.sqrt(w_len) / ds
    for rnd in range(rounds):
        n = len(p)
        if n < 5:
            break
        normal, lo, hi = corridor(m, p, margin, reach, np.interp(np.linspace(0, 1, n), ref_u, ref_ground))
        p = p.copy()
        biggest = 0.0
        starts = range(0 if rnd % 2 == 0 else -(window // 2), n - 1, window - 20) if n > window + 2 else [0]
        for i0 in starts:
            i0, i1 = max(i0, 0), min(i0 + window, n - 1)    # p[i0] and p[i1] stay; the points between may move
            var = np.arange(i0 + 1, i1)
            if len(var) < 1:
                continue
            col = {i: c for c, i in enumerate(var)}
            bends = np.arange(max(1, i0), min(n - 2, i1) + 1)
            segs = np.arange(i0, i1)
            a = np.zeros((2 * (len(bends) + len(segs)), len(var)))
            rhs = np.zeros(a.shape[0])
            r = 0
            for axis in (0, 1):
                for i in bends:                             # bend: p[i-1] - 2 p[i] + p[i+1]
                    for j, coef in ((i - 1, wb), (i, -2 * wb), (i + 1, wb)):
                        if j in col:
                            a[r, col[j]] = coef * normal[j, axis]
                    rhs[r] = -wb * (p[i - 1, axis] - 2 * p[i, axis] + p[i + 1, axis])
                    r += 1
                for i in segs:                              # length: p[i+1] - p[i]
                    if i in col:
                        a[r, col[i]] = -wl * normal[i, axis]
                    if i + 1 in col:
                        a[r, col[i + 1]] = wl * normal[i + 1, axis]
                    rhs[r] = -wl * (p[i + 1, axis] - p[i, axis])
                    r += 1
            move = lsq_linear(a, rhs, bounds=(np.minimum(lo[var], -1e-3), np.maximum(hi[var], 1e-3)),
                              tol=1e-6, max_iter=40, lsq_solver='exact').x
            p[var] += move[:, None] * normal[var]
            lo[var], hi[var] = lo[var] - move, hi[var] - move
            biggest = max(biggest, float(np.abs(move).max()) if len(move) else 0.0)
        p = resample(p, ds)
        if biggest < 0.005 and rnd >= 1:                    # settled to half a centimetre: further rounds change nothing (v67)
            break
    return p


def presmooth(m, pts, ds, safe, iterations=200):
    """Take the stair-steps out of the cell-by-cell route and move it at least `safe` from
    everything (where there is that much room)."""
    p = resample(pts, ds)
    for _ in range(iterations):
        lap = np.zeros_like(p)
        lap[1:-1] = p[:-2] - 2 * p[1:-1] + p[2:]
        new = p + 0.3 * lap
        for _ in range(2):                                 # step back out of anything it was pulled towards
            short = np.clip(safe - m.clearance(new), 0, None)[:, None]
            new = new + short * np.column_stack([m.at(m.gx, new), m.at(m.gy, new)])
        new[0], new[-1] = p[0], p[-1]
        bad = ((m.clearance(new) < np.minimum(m.clearance(p), safe) - 1e-3) |
               (m.at(m.speed_route, new) < 0.98 * m.at(m.speed_route, p)))
        new[bad] = p[bad]
        still = float(np.abs(new - p).max()) < 0.0005       # settled to half a millimetre (v67)
        p = new
        if still:
            break
    return resample(p, ds)


def spline(pts, ds=0.1):
    """Smooth curve through the points. -> (xy, distance along, curvature in 1/m, left positive)."""
    seg = np.hypot(*np.diff(pts, axis=0).T)
    keep = np.concatenate([[True], seg > 1e-6])
    pts = pts[keep]
    if len(pts) < 2:
        raise ValueError('a route needs two different points')
    if len(pts) < 6:                                        # v61: a short route (under ~1.5 m) has too few points for a
        s0 = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])     # cubic spline: put more on its line
        u0 = np.linspace(0, s0[-1], 6)
        pts = np.column_stack([np.interp(u0, s0, pts[:, 0]), np.interp(u0, s0, pts[:, 1])])
    tck, u = splprep([pts[:, 0], pts[:, 1]], s=2e-4 * len(pts), k=3)
    fine = np.linspace(0, 1, max(50, len(pts) * 8))
    x, y = splev(fine, tck)
    length = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    # Include both endpoints even when the length is an exact multiple of ds.
    samples = np.linspace(0, length[-1], max(4, int(math.ceil(length[-1] / ds)) + 1))
    uu = np.interp(samples, length, fine)
    x, y = splev(uu, tck)
    dx, dy = splev(uu, tck, der=1)
    ddx, ddy = splev(uu, tck, der=2)
    curv = (dx * ddy - dy * ddx) / np.maximum((dx * dx + dy * dy) ** 1.5, 1e-9)
    xy = np.column_stack([x, y])
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    return xy, s, curv


def speed_plan(m, xy, s, curv, v_start=0.0, v_end=0.0):
    """Fastest speed the car can hold at every point of this path. -> (speed, total time)."""
    car = m.car
    ground = m.at(m.speed_under_car, xy)
    grip = np.sqrt(car.a_lat / np.maximum(np.abs(curv), 1e-6))
    c = m.clearance(xy)
    near, far, v_near = car.wall_near, car.wall_far, car.wall_speed
    wall = np.where(c >= far, car.v_top, v_near + (car.v_top - v_near) * np.clip((c - near) / (far - near), 0, 1))
    limit = np.minimum.reduce([np.full(len(s), car.v_top), ground, grip, wall])
    limit = np.maximum(limit, min(0.3, car.v_top))
    v = limit.copy()
    v[0] = min(v[0], max(v_start, 0.3))
    for i in range(1, len(v)):                             # cannot accelerate harder than a_acc
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * car.a_acc * (s[i] - s[i - 1])))
    v[-1] = min(v[-1], max(v_end, 0.3))
    for i in range(len(v) - 2, -1, -1):                    # cannot brake harder than a_brake
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * car.a_brake * (s[i + 1] - s[i])))
    time = float(np.sum(np.diff(s) / (0.5 * (v[1:] + v[:-1]))))
    return v, time


class Plan:
    def __init__(self, name, xy, s, curv, v, time, clearance):
        self.name, self.xy, self.s, self.curv, self.v, self.time = name, xy, s, curv, v, time
        self.min_clearance = float(clearance.min())
        self.tightest = float(1.0 / max(np.abs(curv).max(), 1e-9))
        self.length = float(s[-1])


def plan(m, start, goal, widths=(0.0, 0.5, 1.0), margins=(0.15, 0.4, 0.7), raw=None):
    """Route, then the quickest of several widenings (each tried at several distances from the
    walls, because close to a wall the car must go slower). -> (best Plan, the best of each width)
    raw: a route from somewhere else (points, metres), e.g. Nav2's planner, to widen instead."""
    if raw is None:
        raw = route(m, start, goal)
        if raw is None:
            raw = short_route(m, start, goal)
    if raw is None:
        return None, []
    plans = []
    pre = {}                                                # the smoothed route depends on the margin only, not the width
    for w in widths:
        found = []
        for margin in margins:
            try:
                if margin not in pre:
                    pre[margin] = presmooth(m, raw, 0.5, margin + 0.1)
                xy, s, curv = spline(widen(m, raw, w, margin, pre=pre[margin]))
            except (ValueError, TypeError):                 # one widening that cannot be smoothed does not sink the rest
                continue
            c = m.clearance(xy)
            if c.min() < 0.05:
                continue
            v, t = speed_plan(m, xy, s, curv)
            p = Plan({0.0: 'shortest', 1.0: 'widest'}.get(w, 'between'), xy, s, curv, v, t, c)
            p.margin = margin
            if p.tightest >= m.car.min_turn_radius:
                found.append(p)
        if found:
            plans.append(min(found, key=lambda p: p.time))
    return (min(plans, key=lambda p: p.time) if plans else None), plans


# ---------------------------------------------------------------- following the path
class Follower:
    """Pure pursuit with a speed plan and a stop for things that are not on the map."""

    def __init__(self, car, plan, look_time=0.45, look_min=0.6, look_max=2.5, stop_margin=1.2, delay=0.15):
        self.car, self.plan = car, plan
        self.look_time, self.look_min, self.look_max = look_time, look_min, look_max
        self.stop_margin, self.delay = stop_margin, delay
        self.stop_side, self.pass_side, self.pass_speed = 0.10, 0.50, 1.5
        self.i = 0
        self.blocked = self.slowed = False

    def nearest(self, x, y):
        lo, hi = self.i, min(len(self.plan.s), self.i + 60)
        d = np.hypot(self.plan.xy[lo:hi, 0] - x, self.plan.xy[lo:hi, 1] - y)
        self.i = lo + int(np.argmin(d))
        return self.i, float(d.min())

    def step(self, x, y, yaw, v, seen=(), known=None):
        """Where the car is and how fast -> (speed command, steering command).
        seen: (x, y) of everything the sensors see right now, in map coordinates (LiDAR points,
        camera obstacles, people). known: function(points) -> True where the map already has
        something there (a wall the plan allowed for)."""
        p, car = self.plan, self.car
        i, _ = self.nearest(x, y)
        look = min(self.look_max, max(self.look_min, self.look_time * v))
        j = min(len(p.s) - 1, int(np.searchsorted(p.s, p.s[i] + look)))
        tx, ty = p.xy[j]
        ahead = math.hypot(tx - x, ty - y)
        alpha = math.atan2(ty - y, tx - x) - yaw
        steer = math.atan2(2.0 * car.wheelbase * math.sin(alpha), max(ahead, 1e-3))
        steer = max(-car.max_steer, min(car.max_steer, steer))
        k = min(len(p.s) - 1, int(np.searchsorted(p.s, p.s[i] + v * self.delay)))
        speed = float(p.v[k])
        if p.s[-1] - p.s[i] < 0.15:
            speed = 0.0
        # Things in the way. Stop for anything the car would touch; pass slowly anything close
        # that the map did not know about (a person beside the path).
        was, was_slow, self.blocked, self.slowed = self.blocked, self.slowed, False, False
        seen = np.asarray(seen, float).reshape(-1, 2)
        if len(seen):
            seen = seen[np.hypot(seen[:, 0] - x, seen[:, 1] - y) < v * v / car.a_brake + self.stop_margin + 3.0]
        if len(seen):
            stop_by = v * v / (2 * car.a_brake) + self.stop_margin + v * self.delay + (1.0 if was else 0.0)
            slow_by = stop_by + max(0.0, v * v - self.pass_speed ** 2) / (2 * car.a_brake) + (3.0 if was_slow else 1.0)
            end = min(len(p.s) - 1, int(np.searchsorted(p.s, p.s[i] + slow_by)))
            piece = p.xy[i:end + 1:2]
            d = np.hypot(seen[:, None, 0] - piece[None, :, 0], seen[:, None, 1] - piece[None, :, 1])
            near, where = d.min(axis=1), p.s[i:end + 1:2][d.argmin(axis=1)]
            if np.any((near < car.radius + self.stop_side) & (where <= p.s[i] + stop_by)):
                speed, self.blocked = 0.0, True
            else:
                new = near < car.radius + self.pass_side
                if new.any() and known is not None:
                    new[new] = ~np.asarray(known(seen[new]), bool)
                if new.any():
                    speed, self.slowed = min(speed, self.pass_speed), True
        return speed, steer

    def done(self, x, y, v):
        return math.hypot(self.plan.xy[-1, 0] - x, self.plan.xy[-1, 1] - y) < 0.35 and abs(v) < 0.35


class SimCar:
    """A simple car to try the follower on: bicycle model with slow motor, slow servo and errors."""

    def __init__(self, car, x, y, yaw, steer_bias=math.radians(0.7), speed_error=1.03, seed=0):
        self.car, self.x, self.y, self.yaw, self.v, self.steer = car, x, y, yaw, 0.0, 0.0
        self.steer_bias, self.speed_error = steer_bias, speed_error
        self.rng = np.random.default_rng(seed)

    def step(self, speed_cmd, steer_cmd, dt):
        car = self.car
        want = speed_cmd * self.speed_error
        dv = (want - self.v) / car.speed_lag * dt
        self.v += max(-car.a_brake * 1.2 * dt, min(car.a_acc * dt, dv))
        ds = max(-car.steer_rate * dt, min(car.steer_rate * dt, steer_cmd + self.steer_bias - self.steer))
        self.steer += ds
        self.x += self.v * math.cos(self.yaw) * dt
        self.y += self.v * math.sin(self.yaw) * dt
        self.yaw += self.v * math.tan(self.steer) / car.wheelbase * dt

    def believed(self, noise=0.03, shift=(0.0, 0.0)):
        """Where localisation says the car is (noisy, and off by `shift`)."""
        return (self.x + shift[0] + self.rng.normal(0, noise), self.y + shift[1] + self.rng.normal(0, noise),
                self.yaw + self.rng.normal(0, math.radians(0.7)), self.v)


def entry_error(m, plan, start, yaw):
    """Short forward rollout in the planning worker, using the measured heading.

    This is a rejection check on a static grid, not a collision guarantee.
    Integrate at 20 Hz for up to 3 m or 20 seconds, whichever comes first.
    """
    if not np.isfinite([*start, yaw, plan.tightest, plan.min_clearance]).all():
        return 'nonfinite pose or plan'
    if plan.tightest < m.car.min_turn_radius or plan.min_clearance < 0:
        return 'turn radius or map clearance'
    if np.linalg.norm(plan.xy[0] - start) > 0.15:
        return 'path starts away from the measured position'
    sim = SimCar(m.car, *start, yaw, steer_bias=0.0, speed_error=1.0)
    follower = Follower(m.car, plan)
    travelled = 0.0
    points = []
    for _ in range(401):
        points.append((sim.x, sim.y))
        if follower.done(sim.x, sim.y, sim.v) or travelled >= 3.0:
            break
        speed, steer = follower.step(sim.x, sim.y, sim.yaw, sim.v)
        sim.step(speed, steer, 0.05)
        travelled += abs(sim.v) * 0.05
    else:
        return 'entry simulation did not progress'
    xy = np.asarray(points)
    if (not np.isfinite(xy).all() or (xy < 0).any()
            or (xy >= np.array(m.speed.shape) * m.cell).any()
            or m.clearance(xy).min() < 0.05):
        return 'predicted entry lacks clearance'
    return None


def drive(m, plan, things=(), dt=0.02, control_hz=25, timeout=180.0, seed=0, noise=0.03, jump=None,
          steer_bias_deg=0.7, turned_deg=0.0):
    """Follow a plan with the simulated car. things: [(x, y, appears_at, gone_at)] not on the map.
    jump: (at_time, dx, dy) localisation suddenly moves by this much (as when SLAM or GPS corrects).
    turned_deg: the car starts pointing this far off the path.  -> dict of what happened."""
    car = m.car
    yaw0 = math.atan2(plan.xy[3, 1] - plan.xy[0, 1], plan.xy[3, 0] - plan.xy[0, 0]) + math.radians(turned_deg)
    sim = SimCar(car, plan.xy[0, 0], plan.xy[0, 1], yaw0, steer_bias=math.radians(steer_bias_deg), seed=seed)
    f = Follower(car, plan)
    true_path = Follower(car, plan)                        # only to measure how far the real car is from the path
    edge = m.blocked & ~ndimage.binary_erosion(m.blocked)
    edge = (np.argwhere(edge)[::2] + 0.5) * m.cell         # what a LiDAR would see: the real edges of things
    known = lambda pts: m.at(m.dist, pts) < 0.30
    t, cmd, trace, off, clear, side, stopped_for, closest = 0.0, (0.0, 0.0), [], 0.0, 9.9, 0.0, 0.0, 9.9
    every = max(1, int(round(1.0 / (control_hz * dt))))
    n = 0
    while t < timeout:
        if n % every == 0:
            shift = jump[1:] if jump and t >= jump[0] else (0.0, 0.0)
            seen = edge[(np.abs(edge[:, 0] - sim.x) < 6.0) & (np.abs(edge[:, 1] - sim.y) < 6.0)]
            now = [(x, y) for x, y, a, b in things if a <= t < b]
            seen = np.vstack([seen, np.array(now).reshape(-1, 2)]) + np.array(shift)   # seen from where the car thinks it is
            cmd = f.step(*sim.believed(noise, shift), seen=seen, known=known)
            if f.blocked:
                stopped_for += every * dt
        sim.step(cmd[0], cmd[1], dt)
        t += dt
        n += 1
        _, d = true_path.nearest(sim.x, sim.y)
        off = max(off, d)
        clear = min(clear, float(m.clearance([sim.x, sim.y])[0]))
        side = max(side, abs(sim.v * sim.v * math.tan(sim.steer) / car.wheelbase))
        for x, y, a, b in things:
            if a <= t < b:
                closest = min(closest, math.hypot(x - sim.x, y - sim.y))
        trace.append((t, sim.x, sim.y, sim.v))
        if f.done(sim.x + (jump[1] if jump and t >= jump[0] else 0.0), sim.y + (jump[2] if jump and t >= jump[0] else 0.0), sim.v):
            break
    trace = np.array(trace)
    return {'time': t, 'finished': t < timeout, 'off_path': off, 'clearance': clear, 'top': float(trace[:, 3].max()),
            'side_accel': side, 'stopped_for': stopped_for, 'closest_thing': closest, 'trace': trace}


# ------------------------------------------------------------------ what is in front of the car now   (new in fusion v56)
def dense(points, cell=0.15, need=3, reach=15.0):
    """Keep only points that have company: at least `need` points in their cell of `cell` metres and
    the eight cells around it. A lone depth speck then stops nobody; a box, a leg or a kerb gives many."""
    points = np.asarray(points, float).reshape(-1, 2)
    if len(points) < need:
        return points[:0]
    points = points[np.abs(points - np.median(points, axis=0)).max(axis=1) < reach]      # one wild point must not make a huge table
    key = np.floor(points / cell).astype(np.int64)
    key -= key.min(axis=0)
    count = np.zeros(key.max(axis=0) + 1, np.int32)
    np.add.at(count, (key[:, 0], key[:, 1]), 1)
    around = ndimage.uniform_filter(count.astype(float), size=3, mode='constant') * 9.0
    return points[around[key[:, 0], key[:, 1]] > need - 0.5]


def ring(centres, radius=0.5, n=10):
    """Each centre (a person) -> itself plus n points on a circle around it: room kept from people."""
    centres = np.asarray(centres, float).reshape(-1, 2)
    if not len(centres):
        return centres
    a = np.arange(n) * 2 * math.pi / n
    around = centres[:, None, :] + radius * np.stack([np.cos(a), np.sin(a)], axis=1)[None]
    return np.vstack([centres, around.reshape(-1, 2)])


def heading_off(xy, x, y, yaw, ahead=1.0):
    """Radians between the way the car faces and the way the path leaves the car (0 = straight on)."""
    xy = np.asarray(xy, float)
    d = np.hypot(xy[:, 0] - x, xy[:, 1] - y)
    i = int(np.argmin(d))
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy[i:], axis=0).T))])
    j = i + int(np.searchsorted(s, ahead))
    j = min(j, len(xy) - 1)
    if j == i:
        return 0.0
    a = math.atan2(xy[j, 1] - y, xy[j, 0] - x) - yaw
    return abs(math.atan2(math.sin(a), math.cos(a)))


def with_obstacles(m, points, here, room=0.25, reach=10.0):
    """A copy of the map with what the sensors see now blocked as well (for planning a way round).
    Points on the car itself (within its radius) and beyond `reach` metres are left out."""
    points = np.asarray(points, float).reshape(-1, 2)
    speed = m.speed.copy()
    if len(points):
        d = np.hypot(points[:, 0] - here[0], points[:, 1] - here[1])
        points = points[(d > m.car.radius) & (d < reach)]
    if len(points):
        mark = np.zeros(speed.shape, bool)
        ij = np.floor(points / m.cell).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < speed.shape[0]) & (ij[:, 1] < speed.shape[1])
        mark[ij[ok, 0], ij[ok, 1]] = True
        k = max(1, int(round(room / m.cell)))
        yy, xx = np.ogrid[-k:k + 1, -k:k + 1]
        speed[ndimage.binary_dilation(mark, structure=(xx * xx + yy * yy) <= k * k)] = 0.0
    return Map(speed, m.cell, m.car)


def plan_along(m, pts, name='nav2', ds=0.25, slack=0.05):
    """A finished route from elsewhere (Nav2's planner: it already keeps the turning circle and the start
    heading) -> Plan, kept where it is: only smoothed and given speeds. None if it touches something."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    if len(pts) < 2:
        return None
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    if s[-1] < 0.3:
        return None
    u = np.arange(0.0, s[-1], ds)
    if s[-1] - u[-1] > 1e-3:
        u = np.append(u, s[-1])
    pts = np.column_stack([np.interp(u, s, pts[:, 0]), np.interp(u, s, pts[:, 1])])
    if len(pts) < 4:
        pts = np.column_stack([np.interp(np.linspace(0, 1, 4), np.linspace(0, 1, len(pts)), pts[:, i]) for i in (0, 1)])
    xy, s, curv = spline(pts)
    c = m.clearance(xy)
    if c.min() < -slack:                                    # a few cm of slack: Nav2 judges by its own outline of the car
        return None
    v, t = speed_plan(m, xy, s, curv)
    p = Plan(name, xy, s, curv, v, t, c)
    p.margin = None
    return p
