#!/usr/bin/env python3
"""
terrain_profile.py - ramps, curbs, stairs up, drops and stairs down from one depth picture.
No ROS in it (numpy only).      *** Tested on simulated depth only (terrain_sim.py). No real camera data yet. ***

In:  points from the depth camera in the car's frame (x forward, y left, z up, metres): the same
     points obstacle_grid.py makes from the depth picture and the calibrated camera mount.
Out: a fan of cells in front of the camera (2 degrees wide, 10 cm deep), each with a label.

How it decides, walking outward along each 2-degree line of sight:
  1. The ground just in front of the car (0.4 to 1.4 m) is fitted as a plane every picture, so the
     car pitching under braking does not look like a slope. Heights are measured from that plane.
  2. FLAT        the surface carries on at the same height.
     RAMP        it rises or falls smoothly, 3 to 20 degrees (the slope is reported).
     STEP_UP     it jumps up 4 cm or more in one cell: a curb, a wall, a box.
     STAIRS_UP   several jumps up, climbing steeper than a ramp for half a metre or more.
     DROP        the ground stops, there is a stretch with nothing (the edge hides what is below it:
                 a shadow), and beyond it the surface is MEASURED lower by 6 cm or more.
     STAIRS_DOWN the same, but 25 cm or more lower.
     NO_GROUND   the ground stops and nothing at all is seen beyond, where flat ground would have
                 been seen. Could be a deep drop (stairs down look like this from far away, because
                 a camera 26 cm off the ground cannot see down a staircase until it is about 0.5 m
                 from the top step) or could be the camera failing on a blank or sunlit surface.
     UNKNOWN     a stretch with nothing, but ordinary ground seen again beyond it at the same height.

A camera this low sees a drop mostly as a SHADOW: with the edge at distance r and the camera at
height H, ground d lower first shows at r * (H + d) / H. A 12 cm curb seen from 1.5 m shows again at
2.2 m. Anything deeper than about H * (4 / r - 1) shows nothing inside 4 m and can only be NO_GROUND.
"""
import math

import numpy as np

UNSEEN, FLAT, RAMP_UP, RAMP_DOWN, STEP_UP, STAIRS_UP, DROP, STAIRS_DOWN, NO_GROUND, UNKNOWN = range(10)
NAMES = ['unseen', 'flat', 'ramp up', 'ramp down', 'step up', 'stairs up', 'drop', 'stairs down', 'no ground', 'unknown']
BLOCKED = (STEP_UP, STAIRS_UP, DROP, STAIRS_DOWN)          # never drive here
CAUTION = (NO_GROUND,)                                     # slow down; blocked when closer than `no_ground_stop`


class TerrainProfile:
    def __init__(self, camera_x=0.320, camera_height=0.263, min_range=0.35, max_range=4.0, bin_r=0.10,
                 bin_deg=2.0, half_fov_deg=34.0, min_points=3, ground_tol=0.03, ground_tol_per_m=0.02,
                 step_min=0.04, drop_min=0.06, stairs_down_min=0.25, ramp_min_deg=3.0, ramp_max_deg=20.0,
                 ramp_base=0.5, ground_seen_to=2.6, max_height=0.60):
        self.cx, self.ch = camera_x, camera_height
        self.r_edges = np.arange(min_range, max_range + 1e-9, bin_r)
        self.b_edges = np.radians(np.arange(-half_fov_deg, half_fov_deg + 1e-9, bin_deg))
        self.r = 0.5 * (self.r_edges[:-1] + self.r_edges[1:])
        self.bearing = 0.5 * (self.b_edges[:-1] + self.b_edges[1:])
        self.min_points, self.tol, self.tol_m = min_points, ground_tol, ground_tol_per_m
        self.step_min, self.drop_min, self.stairs_down_min = step_min, drop_min, stairs_down_min
        self.ramp_min, self.ramp_max = math.tan(math.radians(ramp_min_deg)), math.tan(math.radians(ramp_max_deg))
        self.ramp_cells = max(2, int(round(ramp_base / bin_r)))
        self.ground_seen_to, self.max_height, self.bin_r = ground_seen_to, max_height, bin_r

    def near_plane(self, pts):
        """The ground right in front of the car as z = a x + b y + c. -> (a, b, c, how many points)"""
        near = pts[(pts[:, 0] > 0.4) & (pts[:, 0] < 1.4) & (np.abs(pts[:, 1]) < 0.5) & (np.abs(pts[:, 2]) < 0.15)]
        coef = np.zeros(3)
        if len(near) < 30:
            return 0.0, 0.0, 0.0, len(near)
        for _ in range(3):
            a = np.column_stack([near[:, 0], near[:, 1], np.ones(len(near))])
            coef = np.linalg.lstsq(a, near[:, 2], rcond=None)[0]
            keep = np.abs(a @ coef - near[:, 2]) < 0.025
            if keep.sum() < 30:
                break
            near = near[keep]
        return coef[0], coef[1], coef[2], len(near)

    def classify(self, pts, pitch=0.0):
        """pts (n, 3) in the car's frame. pitch: the car's nose-up tilt from the IMU (rad), so a slope
        is reported against level ground and not against the car.
        -> dict: label[bearing, range], height, slope_deg, plane, and x, y of every cell centre."""
        a, b, c, n_near = self.near_plane(pts)
        h = pts[:, 2] - (a * pts[:, 0] + b * pts[:, 1] + c)
        dx, dy = pts[:, 0] - self.cx, pts[:, 1]
        rng, brg = np.hypot(dx, dy), np.arctan2(dy, dx)
        nb, nr = len(self.bearing), len(self.r)
        ib, ir = np.digitize(brg, self.b_edges) - 1, np.digitize(rng, self.r_edges) - 1
        ok = (ib >= 0) & (ib < nb) & (ir >= 0) & (ir < nr) & (h < self.max_height + 0.5)
        flat = ib[ok] * nr + ir[ok]
        order = np.argsort(flat, kind='stable')
        flat, hs = flat[order], h[ok][order]
        count = np.bincount(flat, minlength=nb * nr).reshape(nb, nr)
        med = np.full(nb * nr, np.nan)
        top = np.full(nb * nr, np.nan)
        low = np.full(nb * nr, np.nan)
        starts = np.flatnonzero(np.diff(np.concatenate([[-1], flat])))
        for s, e in zip(starts, np.concatenate([starts[1:], [len(flat)]])):
            if e - s >= self.min_points:
                v = hs[s:e]
                med[flat[s]], top[flat[s]], low[flat[s]] = np.median(v), np.percentile(v, 90), np.percentile(v, 10)
        med, top, low = med.reshape(nb, nr), top.reshape(nb, nr), low.reshape(nb, nr)
        label = np.zeros((nb, nr), np.uint8)
        slope = np.zeros((nb, nr))
        tilt = math.tan(pitch) + a                          # the near ground's own slope against level
        for i in range(nb):
            self.walk(med[i], top[i], low[i], label[i], slope[i], tilt * math.cos(self.bearing[i]))
        x = self.cx + self.r[None, :] * np.cos(self.bearing[:, None])
        y = self.r[None, :] * np.sin(self.bearing[:, None])
        return dict(label=label, height=med, slope_deg=np.degrees(np.arctan(slope)), x=x, y=y,
                    plane=(a, b, c), near_points=n_near, count=count)

    def walk(self, med, top, low, label, slope, tilt):
        """One line of sight, near to far."""
        r, seen = self.r, np.isfinite(med)
        last = None                                         # the last cell where a surface was seen
        risers = []
        for k in range(len(r)):
            if not seen[k]:
                continue
            tol = self.tol + self.tol_m * r[k]
            if last is None:
                label[k] = FLAT if abs(med[k]) <= tol + 0.02 else (STEP_UP if med[k] > 0 else DROP)
                last = k
                continue
            dh, gap = med[k] - med[last], k - last - 1
            # Ground, then nothing, then a lower surface. An edge hides what is below it, so the first
            # thing seen past a drop lies on the line of sight that grazes the edge: it falls away at
            # camera height / distance. A ramp that can be seen at all falls away more gently than that.
            grazing = self.ch / max(r[last], 0.3)
            if (gap >= 2 and dh <= -(self.drop_min + 0.01 * r[k]) and
                    -dh / (r[k] - r[last]) >= 0.75 * grazing):
                kind = STAIRS_DOWN if -dh >= self.stairs_down_min else DROP
                label[last + 1:k + 1] = kind
            else:
                if gap >= 1:
                    label[last + 1:k] = UNKNOWN
                spread = top[k] - low[k]
                rise_here = max(dh, top[k] - med[last]) if spread >= self.step_min else dh
                if rise_here >= self.step_min + 0.005 * r[k] and gap <= 2:
                    label[k] = STEP_UP
                    risers.append(k)
                elif dh <= -(self.drop_min + 0.01 * r[k]) and gap <= 1:
                    label[k] = DROP                         # seen all the way down: a short, steep fall
                else:
                    j = k - self.ramp_cells                 # slope over half a metre of seen surface
                    back = [q for q in range(max(j, 0), k) if seen[q] and label[q] in (FLAT, RAMP_UP, RAMP_DOWN)]
                    s = (med[k] - med[back[0]]) / (r[k] - r[back[0]]) if back and r[k] - r[back[0]] >= 0.3 else 0.0
                    slope[k] = s + tilt
                    if self.ramp_min <= abs(s) <= self.ramp_max * 1.3:
                        label[k] = RAMP_UP if s > 0 else RAMP_DOWN
                    else:
                        label[k] = FLAT
            last = k
        # several risers climbing steeply: stairs
        if len(risers) >= 2:
            first, final = risers[0], risers[-1]
            climb = (np.nanmax(top[first:final + 1]) - med[max(first - 1, 0)] if seen[max(first - 1, 0)] else 0.0)
            run = r[final] - r[first] + self.bin_r
            if run >= 0.3 and climb / run > self.ramp_max:
                label[first:final + 1][np.isin(label[first:final + 1], (STEP_UP, FLAT, RAMP_UP, UNKNOWN))] = STAIRS_UP
        # the ground stops and nothing is seen beyond, where flat ground would still be seen
        if np.any(np.isin(label, BLOCKED)):
            return                                          # already blocked nearer: what lies beyond does not matter
        if last is not None and label[last] in (FLAT, RAMP_UP, RAMP_DOWN) and r[last] < self.ground_seen_to - self.bin_r:
            end = int(np.searchsorted(r, self.ground_seen_to))
            label[last + 1:end] = NO_GROUND
        elif last is None:
            label[:int(np.searchsorted(r, self.ground_seen_to))] = NO_GROUND

    def first(self, out, kinds, width=0.25):
        """Distance ahead (m from the car's reference point) to the nearest cell of these kinds straight in
        front of the car (within `width` either side), or None."""
        hit = np.isin(out['label'], kinds) & (np.abs(out['y']) <= width)
        # at least 3 cells, so one noisy cell is not a staircase
        return float(np.sort(out['x'][hit])[2]) if hit.sum() >= 3 else None
