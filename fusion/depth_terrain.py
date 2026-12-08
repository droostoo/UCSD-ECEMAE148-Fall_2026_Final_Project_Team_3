#!/usr/bin/env python3
"""
depth_terrain.py - slopes, steps, stairs and drops from the depth camera, as a map layer.   (new in v47)

terrain_profile.py judges ONE depth picture: a fan of cells in front of the car, each labelled flat,
ramp, step up, stairs up, drop, stairs down or "no ground seen". This file collects those fans on
the map: every picture votes for the cells it saw, and a cell gets the kind most pictures agree on.
obstacle_grid.py runs it (profile: true in config/fusion.yaml) and publishes /camera/profile_grid.

What a cell of /camera/profile_grid says (nav_msgs/OccupancyGrid, 10 cm cells):
     -1         not seen
      0         flat ground
     20 to 60   a ramp, up or down: 20 at 3 degrees, 60 at 23 degrees and steeper
     80         the ground was seen to stop and nothing was seen beyond (a deep drop, or the camera
                seeing nothing on a blank or sunlit surface: it cannot tell which)
     99         a step up or stairs up (a curb, a wall, a box)
    100         a drop or stairs down
Plain numpy, no ROS.   *** terrain_profile.py is tested on simulated depth only. ***
"""
import numpy as np

import terrain_profile as tp

UNSEEN, FLAT, NO_GROUND, STEP, DROP = -1, 0, 80, 99, 100
RAMP_MIN, RAMP_MAX = 20, 60
K_FLAT, K_RAMP, K_UP, K_DOWN, K_NONE = range(5)
KIND_OF = {tp.FLAT: K_FLAT, tp.RAMP_UP: K_RAMP, tp.RAMP_DOWN: K_RAMP, tp.STEP_UP: K_UP, tp.STAIRS_UP: K_UP,
           tp.DROP: K_DOWN, tp.STAIRS_DOWN: K_DOWN, tp.NO_GROUND: K_NONE}


def ramp_cost(slope_deg):
    """3 degrees -> 20, 23 degrees and more -> 60."""
    return np.clip(RAMP_MIN + 2.0 * (np.abs(slope_deg) - 3.0), RAMP_MIN, RAMP_MAX)


# The smallest patch (cells touching each other, corners included) that is kept, by kind. From the first
# map made in mapping mode (plaza5_full, 8 Dec): of 1173 ramp cells 968 lay in patches under 10 cells,
# scattered over flat pavement (depth noise); a real ramp is metres long. Steps and drops are edges: a 30 cm
# piece of curb is 3 cells. A patch smaller than this becomes flat ground.
DEFAULT_PATCH = {'ramp': 25, 'step': 3, 'drop': 3, 'no_ground': 6}


def drop_specks(cost, min_patch):
    """Kinds standing in patches smaller than min_patch[kind] cells -> FLAT. Needs OpenCV; without it nothing is removed."""
    try:
        import cv2
    except Exception:
        return cost
    out = cost.copy()
    for kind, mask in (('ramp', (cost >= RAMP_MIN) & (cost <= RAMP_MAX)), ('step', cost == STEP), ('drop', cost == DROP),
                       ('no_ground', cost == NO_GROUND)):
        need = int(min_patch.get(kind, 1))
        if need <= 1 or not mask.any():
            continue
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        small = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < need)
        small = small[small != 0]
        if len(small):
            out[np.isin(lab, small)] = FLAT
    return out


class ProfileGrid:
    # v49: a step or drop must be what most pictures of that cell say (share 0.5, was 0.25), seen at least 3
    # times (was 2), and only from within 2.5 m (was 4): on 40 real pictures false drops on open floor rose from
    # under 1.5 % of cells within 2 m to 6 to 12 % beyond (depth noise grows with the square of the distance).
    def __init__(self, size_m=100.0, cell=0.10, min_votes=3, share=0.5, max_votes=200, blocked_range=2.5,
                 min_patch=None):
        self.cell, self.n = cell, int(round(size_m / cell))
        self.min_votes, self.share, self.max_votes, self.blocked_range = min_votes, share, max_votes, blocked_range
        self.min_patch = dict(DEFAULT_PATCH) if min_patch is None else min_patch
        self.votes = np.zeros((5, self.n * self.n), np.uint16)
        self.slope = np.zeros(self.n * self.n, np.float32)       # sum of |slope| in degrees over the ramp votes
        self.origin = None
        self.pictures = 0

    def update(self, out, x, y, yaw):
        """out: what TerrainProfile.classify returned. x, y, yaw: where the car is on the map."""
        if self.origin is None:
            self.origin = np.array([x, y], np.float64) - 0.5 * self.n * self.cell
        self.pictures += 1
        label = out['label']
        c, s = np.cos(yaw), np.sin(yaw)
        mx = x + c * out['x'] - s * out['y']
        my = y + s * out['x'] + c * out['y']
        i = np.floor((mx - self.origin[0]) / self.cell).astype(np.int64)
        j = np.floor((my - self.origin[1]) / self.cell).astype(np.int64)
        ok = (i >= 0) & (i < self.n) & (j >= 0) & (j < self.n)
        far = np.hypot(out['x'], out['y']) > self.blocked_range
        flat = i * self.n + j
        for code, kind in KIND_OF.items():
            m = ok & (label == code)
            if kind in (K_UP, K_DOWN, K_NONE):
                m &= ~far
            if not m.any():
                continue
            cells = np.unique(flat[m])                           # one vote a picture, however many fan cells land there
            v = self.votes[kind]
            v[cells] = np.minimum(v[cells].astype(np.int32) + 1, self.max_votes)
            if kind == K_RAMP:
                first = np.unique(flat[m], return_index=True)[1]   # one slope a picture for each cell
                self.slope[flat[m][first]] += np.abs(out['slope_deg'][m][first])

    def kinds(self):
        """-> (cost grid int8 [n, n] indexed [i = x, j = y], mean ramp slope in degrees)."""
        v = self.votes.astype(np.int32)
        total = v.sum(axis=0)
        need = np.maximum(self.min_votes, self.share * total)
        cost = np.full(total.shape, UNSEEN, np.int8)
        seen = total >= self.min_votes
        cost[seen] = FLAT
        ground = v[K_FLAT] + v[K_RAMP]
        ramp = seen & (v[K_RAMP] >= self.min_votes) & (v[K_RAMP] * 2 >= ground)
        mean = np.zeros(total.shape, np.float32)
        mean[ramp] = self.slope[ramp] / v[K_RAMP][ramp]
        cost[ramp] = ramp_cost(mean[ramp]).astype(np.int8)
        none = seen & (v[K_NONE] >= 3) & (v[K_NONE] * 2 > total)
        cost[none] = NO_GROUND
        up = seen & (v[K_UP] >= need)
        down = seen & (v[K_DOWN] >= need)
        cost[up & (v[K_UP] >= v[K_DOWN])] = STEP
        cost[down & (v[K_DOWN] > v[K_UP])] = DROP
        cost = drop_specks(cost.reshape(self.n, self.n), self.min_patch)
        return cost, mean.reshape(self.n, self.n)

    def occupancy(self):
        """-> (data int8 [rows y, cols x], corner x, corner y) cropped to what was seen, or None."""
        if self.origin is None:
            return None
        cost, _ = self.kinds()
        seen = cost != UNSEEN
        if not seen.any():
            return None
        xs, ys = np.flatnonzero(seen.any(axis=1)), np.flatnonzero(seen.any(axis=0))
        x0, x1, y0, y1 = xs[0], xs[-1] + 1, ys[0], ys[-1] + 1
        return cost[x0:x1, y0:y1].T.copy(), self.origin[0] + x0 * self.cell, self.origin[1] + y0 * self.cell

    def counts(self):
        cost, _ = self.kinds()
        return dict(flat=int((cost == FLAT).sum()), ramp=int(((cost >= RAMP_MIN) & (cost <= RAMP_MAX)).sum()),
                    no_ground=int((cost == NO_GROUND).sum()), step=int((cost == STEP).sum()), drop=int((cost == DROP).sum()))


def describe(grid):
    """An occupancy array in the coding above -> dict of cell counts (for info.txt)."""
    g = np.asarray(grid)
    return dict(flat=int((g == FLAT).sum()), ramp=int(((g >= RAMP_MIN) & (g <= RAMP_MAX)).sum()),
                no_ground=int((g == NO_GROUND).sum()), step=int((g == STEP).sum()), drop=int((g == DROP).sum()))
