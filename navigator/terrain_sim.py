#!/usr/bin/env python3
"""
terrain_sim.py - try terrain_profile.py on made-up ground, with a made-up depth camera.

    python3 terrain_sim.py            every case, 5 noisy pictures each, PASS/FAIL
    python3 terrain_sim.py --show     also draw each case as text: one line of sight straight ahead

The camera is the car's: 26.3 cm up, 32 cm ahead of the reference point, tilted 10 degrees down,
72 x 50 degrees, range 0.35 to 4 m. Depth error grows with distance squared (0.6 cm at 1 m, 2.4 cm at
2 m, 10 cm at 4 m), 5% of pixels missing. These are typical figures for this camera, not measured on ours.
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import terrain_profile as tp

CAM_X, CAM_Z, CAM_PITCH = 0.320, 0.263, math.radians(10.0)


def picture(ground, seed=0, car_pitch=0.0, blank=None, cols=160, rows=400):
    """Points the depth camera would give, in the car's frame. ground(x, y) -> height.
    car_pitch: nose down (rad), as under braking. blank: (x0, x1) stretch of ground giving no depth."""
    rng = np.random.default_rng(seed)
    u = np.tan(np.radians(36.0)) * np.linspace(-1, 1, cols)
    v = np.tan(np.radians(25.0)) * np.linspace(-1, 1, rows)
    uu, vv = np.meshgrid(u, v)
    d = np.stack([np.ones_like(uu), -uu, -vv], axis=-1).reshape(-1, 3)      # x forward, y left, z up, per unit depth
    tilt = CAM_PITCH + car_pitch

    def turn(p, ang):                                       # nose down by ang
        c, s = math.cos(ang), math.sin(ang)
        return np.column_stack([c * p[:, 0] + s * p[:, 2], p[:, 1], -s * p[:, 0] + c * p[:, 2]])

    d_world = turn(d, tilt)
    origin = turn(np.array([[CAM_X, 0.0, CAM_Z]]), car_pitch)[0]
    depth = np.full(len(d), np.nan)
    alive = np.ones(len(d), bool)
    for t in np.arange(0.30, 6.0, 0.01):
        p = origin + t * d_world[alive]
        hit = p[:, 2] <= ground(p[:, 0], p[:, 1])
        idx = np.flatnonzero(alive)[hit]
        depth[idx] = t
        alive[idx] = False
    ok = np.isfinite(depth) & (depth >= 0.35) & (depth <= 4.0) & (rng.random(len(d)) > 0.05)
    world = origin + depth[ok, None] * d_world[ok]
    if blank:
        keep = ~((world[:, 0] > blank[0]) & (world[:, 0] < blank[1]) & (world[:, 2] < 0.03))
        ok[np.flatnonzero(ok)[~keep]] = False
    depth = depth[ok] + rng.normal(0, 0.006 * depth[ok] ** 2)
    return turn(origin + depth[:, None] * d_world[ok], -car_pitch)          # back into the car's (tilted) frame


def stairs(x, x0, rise, run, n):
    return np.clip(np.floor((x - x0) / run) + 1, 0, n) * rise


CASES = [
    # name, ground(x, y), extra picture settings, what must be found: (kinds, from, to) or None for "nothing blocks"
    ('flat', lambda x, y: 0 * x, {}, None),
    ('flat, car braking (3 deg nose down)', lambda x, y: 0 * x, dict(car_pitch=math.radians(3)), None),
    ('flat with a blank patch 1.5-2.0 m', lambda x, y: 0 * x, dict(blank=(1.5, 2.0)), None),
    ('ramp up 6 deg from 1.5 m', lambda x, y: np.clip(x - 1.5, 0, None) * math.tan(math.radians(6)), {},
     ((tp.RAMP_UP,), 1.5, 2.4)),
    ('ramp down 6 deg from 1.5 m', lambda x, y: -np.clip(x - 1.5, 0, None) * math.tan(math.radians(6)), {},
     ((tp.RAMP_DOWN,), 1.5, 2.4)),
    ('curb up 12 cm at 1.5 m', lambda x, y: np.where(x > 1.5, 0.12, 0.0), {}, ((tp.STEP_UP, tp.STAIRS_UP), 1.35, 1.7)),
    ('box 30 cm high at 2.0 m', lambda x, y: np.where((x > 2.0) & (x < 2.4) & (np.abs(y) < 0.3), 0.30, 0.0), {},
     ((tp.STEP_UP, tp.STAIRS_UP), 1.85, 2.2)),
    ('stairs up from 1.5 m', lambda x, y: stairs(x, 1.5, 0.17, 0.29, 8), {}, ((tp.STAIRS_UP,), 1.35, 1.7)),
    ('curb down 12 cm at 1.5 m', lambda x, y: np.where(x > 1.5, -0.12, 0.0), {}, ((tp.DROP, tp.STAIRS_DOWN), 1.4, 1.8)),
    ('stairs down from 1.5 m', lambda x, y: -stairs(x, 1.5, 0.17, 0.29, 4), {},
     ((tp.DROP, tp.STAIRS_DOWN, tp.NO_GROUND), 1.4, 1.8)),
    ('bump 2 cm at 1.5 m (must be ignored)', lambda x, y: np.where((x > 1.5) & (x < 1.7), 0.02, 0.0), {}, None),
    ('side slope 2 deg (must be ignored)', lambda x, y: y * math.tan(math.radians(2)), {}, None),
    ('curb up 5 cm at 1.2 m', lambda x, y: np.where(x > 1.2, 0.05, 0.0), {}, ((tp.STEP_UP, tp.STAIRS_UP), 1.05, 1.4)),
    ('ramp up 12 deg from 1.5 m', lambda x, y: np.clip(x - 1.5, 0, None) * math.tan(math.radians(12)), {},
     ((tp.RAMP_UP,), 1.5, 2.4)),
    ('curb down 8 cm at 1.2 m', lambda x, y: np.where(x > 1.2, -0.08, 0.0), {}, ((tp.DROP, tp.STAIRS_DOWN), 1.1, 1.5)),
    ('curb down 12 cm at 2.5 m', lambda x, y: np.where(x > 2.5, -0.12, 0.0), {},
     ((tp.DROP, tp.STAIRS_DOWN, tp.NO_GROUND), 2.3, 2.9)),
    ('stairs down from 2.2 m', lambda x, y: -stairs(x, 2.2, 0.17, 0.29, 4), {},
     ((tp.DROP, tp.STAIRS_DOWN, tp.NO_GROUND), 2.1, 2.5)),
    ('stairs down from 0.9 m', lambda x, y: -stairs(x, 0.9, 0.17, 0.29, 4), {},
     ((tp.STAIRS_DOWN, tp.DROP), 0.8, 1.2)),
]


def run(show=False, pictures=10):
    prof = tp.TerrainProfile()
    bad = 0
    print('%-38s %-6s %s' % ('case', '', 'straight ahead'))
    for name, ground, extra, want in CASES:
        results = []
        for seed in range(pictures):
            out = prof.classify(picture(ground, seed=seed, **extra))
            block = prof.first(out, tp.BLOCKED)
            caution = prof.first(out, tp.CAUTION)
            if want is None:
                good = block is None and caution is None
                found = None
            else:
                found = prof.first(out, want[0])
                good = found is not None and want[1] <= found <= want[2]
                if tp.RAMP_UP in want[0] or tp.RAMP_DOWN in want[0]:
                    good = good and block is None           # a ramp must not be called a step or a drop
            results.append((good, found, block, caution, out))
        ok = sum(r[0] for r in results) >= 0.8 * pictures      # single pictures are voted together on the car
        bad += not ok
        g, found, block, caution, out = results[0]
        mid = len(prof.bearing) // 2
        what = []
        if found is not None:
            kinds = sorted(set(out['label'][np.isin(out['label'], want[0]) & (np.abs(out['y']) <= 0.25)].tolist()))
            what.append('%s at %.2f m' % (' / '.join(tp.NAMES[k] for k in kinds), found))
            if tp.RAMP_UP in want[0] or tp.RAMP_DOWN in want[0]:
                sl = out['slope_deg'][np.isin(out['label'], want[0]) & (np.abs(out['y']) <= 0.25)]
                what.append('slope %.1f deg' % np.median(sl))
        if block is not None and (want is None or tp.RAMP_UP in want[0] or tp.RAMP_DOWN in want[0]):
            what.append('WRONGLY blocked at %.2f m' % block)
        if want is None and caution is not None:
            what.append('WRONGLY no-ground at %.2f m' % caution)
        if not what:
            what.append('nothing in the way')
        print('%-38s %-6s %s  (%d of %d pictures right)' % (name, 'PASS' if ok else 'FAIL', ', '.join(what),
                                                            sum(r[0] for r in results), pictures))
        if show:
            code = '.fRrS^DVn?'
            line = ''.join(code[k] for k in out['label'][mid])
            print('    0.35 m |%s| 4 m' % line)
    if show:
        print('    . unseen  f flat  R ramp up  r ramp down  S step up  ^ stairs up  D drop  V stairs down  n no ground  ? unknown')
    print('\n%s' % ('ALL PASS' if not bad else '%d FAILED' % bad))
    return bad


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--show', action='store_true')
    sys.exit(1 if run(ap.parse_args().show) else 0)
