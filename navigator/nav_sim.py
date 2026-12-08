#!/usr/bin/env python3
"""
nav_sim.py - try the navigator on made-up campus maps, with no car and no ROS.

    python3 nav_sim.py              all scenarios, a table, PASS/FAIL, and nav_sim.png
    python3 nav_sim.py --no-picture table only (no matplotlib needed)
    python3 nav_sim.py --seeds 10   repeat every drive with 10 different sets of errors

Each scenario: plan a route on the map, widen it three ways, pick the quickest, then drive it with
a simulated car whose motor and servo are slow, whose steering is 0.7 degrees off centre, whose
speed reads 3% wrong and whose position is a few centimetres noisy. Needs nav_core.py beside it.
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nav_core as nc

PAVE, GRASS, GRAVEL = 4.0, 1.2, 2.5          # speed allowed on each ground (m/s) - first guesses
CELL = 0.1


class Builder:
    """Paint a map in metres. Everything starts as `ground`."""

    def __init__(self, w, h, ground=0.0):
        self.s = np.full((int(round(w / CELL)), int(round(h / CELL))), float(ground))

    def box(self, x0, y0, x1, y1, speed):
        self.s[int(round(x0 / CELL)):int(round(x1 / CELL)), int(round(y0 / CELL)):int(round(y1 / CELL))] = speed
        return self

    def disc(self, x, y, r, speed=0.0):
        ix, iy = np.indices(self.s.shape)
        self.s[np.hypot((ix + 0.5) * CELL - x, (iy + 0.5) * CELL - y) <= r] = speed
        return self

    def map(self, car):
        self.s[[0, -1], :] = 0.0
        self.s[:, [0, -1]] = 0.0
        return nc.Map(self.s, CELL, car)


def scenarios(car):
    out = []
    # 1 - a walkway turning 90 degrees between two buildings
    b = Builder(30, 30).box(2, 2, 5.5, 28, PAVE).box(2, 24.5, 28, 28, PAVE)
    out.append(dict(name='corner', what='3.5 m walkway, 90 degree corner between buildings',
                    map=b.map(car), start=(3.75, 3.5), goal=(26.5, 26.25)))
    # 2 - a quad: paved paths round a lawn. Slow grass: go round. Fast grass: cut across.
    for label, grass in (('quad, slow grass', GRASS), ('quad, firm grass', 3.2)):
        b = Builder(60, 44).box(3, 3, 57, 41, PAVE).box(7, 7, 53, 37, grass)
        b.box(26, 18, 34, 26, 0.0).disc(15, 30, 1.2).disc(44, 13, 1.2)          # a building and two trees on the lawn
        out.append(dict(name=label, what='paths round a lawn (%.1f m/s on grass), goal at the far corner' % grass,
                        map=b.map(car), start=(5, 5), goal=(55, 39)))
    # 3 - planters down a walkway
    b = Builder(50, 12).box(1, 3, 49, 9, PAVE)
    for i, x in enumerate(range(9, 45, 6)):
        b.disc(x, 4.6 if i % 2 else 7.4, 1.1)
    out.append(dict(name='planters', what='6 m walkway with planters left and right',
                    map=b.map(car), start=(3, 6), goal=(47, 6)))
    # 4 - a gap between bollards, 1.1 m wide
    b = Builder(30, 14).box(1, 2, 29, 12, PAVE).box(14.8, 2, 15.2, 6.45, 0.0).box(14.8, 7.55, 15.2, 12, 0.0)
    out.append(dict(name='gap 1.1 m', what='wall across the path with a 1.1 m gap',
                    map=b.map(car), start=(3, 4), goal=(27, 10)))
    # 5 - someone steps onto the path (not on the map), stands 4 s, walks off
    b = Builder(40, 10).box(1, 2, 39, 8, PAVE)
    out.append(dict(name='person', what='straight walkway; a person steps out 17 m ahead and stays 8 s',
                    map=b.map(car), start=(3, 5), goal=(37, 5), things=[(20.0, 5.0, 2.5, 10.5)]))
    # 6 - the goal is walled in: must say so, not drive
    b = Builder(20, 20).box(1, 1, 19, 19, PAVE).box(12, 12, 17, 12.4, 0).box(12, 16.6, 17, 17, 0)
    b.box(12, 12, 12.4, 17, 0).box(16.6, 12, 17, 17, 0)
    out.append(dict(name='walled in', what='goal inside a closed fence', map=b.map(car), start=(3, 3),
                    goal=(14.5, 14.5), expect_none=True))
    return out


def run(sc, seeds=1):
    m = sc['map']
    best, plans = nc.plan(m, sc['start'], sc['goal'])
    res = dict(sc=sc, best=best, plans=plans, drives=[], checks=[])
    ok = lambda name, good, detail='': res['checks'].append((name, bool(good), detail))
    if sc.get('expect_none'):
        ok('says there is no way', best is None)
        return res
    ok('found a way', best is not None)
    if best is None:
        return res
    ok('car can make every turn', best.tightest >= m.car.min_turn_radius,
       'tightest %.2f m, car needs %.2f m' % (best.tightest, m.car.min_turn_radius))
    ok('plan keeps off the walls', best.min_clearance >= 0.10, '%.2f m' % best.min_clearance)
    for seed in range(seeds):
        res['drives'].append(nc.drive(m, best, things=sc.get('things', ()), seed=seed))
    d = res['drives']
    worst = lambda k, f=max: f(x[k] for x in d)
    ok('reaches the goal', all(x['finished'] for x in d))
    ok('stays on the path', worst('off_path') < 0.30, 'worst %.2f m off' % worst('off_path'))
    ok('never touches anything', worst('clearance', min) > 0.0, 'closest %.2f m' % worst('clearance', min))
    ok('drive time near the plan', abs(np.mean([x['time'] for x in d]) - best.time) < 0.15 * best.time + 1.0 +
       worst('stopped_for'), '%.1f s driven, %.1f s planned' % (np.mean([x['time'] for x in d]), best.time))
    if sc.get('things'):
        ok('stops for the person', worst('stopped_for', min) > 1.0 and worst('closest_thing', min) > 0.9,
           'stood %.1f s, closest %.2f m' % (worst('stopped_for', min), worst('closest_thing', min)))
    return res


def stress(results):
    """The same drives with worse errors, to find where it stops being safe."""
    cases = [('as above (3 cm noise)', {}),
             ('10 cm position noise', dict(noise=0.10)),
             ('steering 2 deg off centre', dict(steer_bias_deg=2.0)),
             ('position jumps 0.3 m sideways', 0.3), ('position jumps 0.6 m sideways', 0.6),
             ('starts 60 deg off the path', dict(turned_deg=60.0))]
    print('\nSTRESS  (worst over the drivable scenarios: how far off the path, and how close to anything)')
    print('  %-32s %10s %10s' % ('', 'off path', 'nearest'))
    for label, kw in cases:
        off, near, stuck = 0.0, 9.9, []
        for r in results:
            if r['best'] is None or r['sc'].get('things'):
                continue
            if not isinstance(kw, dict):                   # a jump, sideways to the path, a third of the way along
                p = r['best']
                i = len(p.s) // 3
                d = p.xy[i + 1] - p.xy[i]
                d = d / np.hypot(*d)
                kw_ = dict(jump=(p.time / 3, -d[1] * kw, d[0] * kw))
            else:
                kw_ = kw
            d = nc.drive(r['sc']['map'], r['best'], timeout=60.0, **kw_)
            off, near = max(off, d['off_path']), min(near, d['clearance'])
            if not d['finished']:
                stuck.append(r['sc']['name'])
        print('  %-32s %9.2fm %9.2fm   %s%s' % (label, off, near, 'HIT SOMETHING  ' if near <= 0 else '',
                                             ('stopped and waited in: ' + ', '.join(stuck)) if stuck else 'all finished'))


def table(results):
    print('\nPLANS  (time = what the speed plan says; * = the one chosen)')
    print('  %-18s %-9s %8s %8s %11s %10s %10s' % ('scenario', 'path', 'length', 'time', 'tightest', 'slowest', 'nearest'))
    print('  %-18s %-9s %8s %8s %11s %10s %10s' % ('', '', 'm', 's', 'turn m', 'point m/s', 'wall m'))
    for r in results:
        for p in r['plans']:
            inner = p.v[(p.s > 5) & (p.s < p.length - 5)]
            print('  %-18s %-9s %8.1f %8.2f %11.2f %10.2f %10.2f %s' % (r['sc']['name'], p.name, p.length, p.time,
                                                              min(p.tightest, 99.0), inner.min() if len(inner) else 0, p.min_clearance,
                                                              '*' if p is r['best'] else ''))
        if not r['plans']:
            print('  %-18s no way to the goal' % r['sc']['name'])
    print('\nDRIVES  (simulated car following the chosen path)')
    print('  %-18s %7s %8s %9s %9s %9s %8s' % ('scenario', 'time s', 'top m/s', 'off path', 'nearest', 'side g', 'stopped'))
    for r in results:
        for d in r['drives'][:1]:
            print('  %-18s %7.1f %8.2f %8.2fm %8.2fm %9.2f %7.1fs' % (r['sc']['name'], d['time'], d['top'], d['off_path'],
                                                                   d['clearance'], d['side_accel'] / 9.81, d['stopped_for']))
    print('\nCHECKS')
    bad = 0
    for r in results:
        for name, good, detail in r['checks']:
            bad += not good
            print('  %-4s %-18s %-28s %s' % ('PASS' if good else 'FAIL', r['sc']['name'], name, detail))
    print('\n%s' % ('ALL PASS' if not bad else '%d FAILED' % bad))
    return bad


def picture(results, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    ink, ink2 = '#191919', '#666666'
    speed_map = LinearSegmentedColormap.from_list('speed', ['#cce3fd', '#519ced', '#1757ac', '#0e3d7e'])
    ground = ListedColormap(['#8f8f8f', '#dfe9d6', '#ece6d8', '#ffffff'])     # blocked, grass, gravel, pavement
    show = [r for r in results if r['best'] is not None]
    fig, axes = plt.subplots(len(show), 2, figsize=(15, 3.9 * len(show)), gridspec_kw={'width_ratios': [2.1, 1]})
    fig.patch.set_facecolor('white')
    for (ax, bx), r in zip(axes, show):
        m, best, sc = r['sc']['map'], r['best'], r['sc']
        kind = np.where(m.blocked, 0, np.where(m.speed < 2.0, 1, np.where(m.speed < 3.5, 2, 3)))
        w, h = m.speed.shape[0] * m.cell, m.speed.shape[1] * m.cell
        ax.imshow(kind.T, origin='lower', extent=[0, w, 0, h], cmap=ground, vmin=0, vmax=3, interpolation='nearest')
        for p in r['plans']:
            if p is not best:
                ax.plot(p.xy[:, 0], p.xy[:, 1], color='#f47230', lw=1.2, ls=(0, (4, 3)), zorder=2)
        seg = np.stack([best.xy[:-1], best.xy[1:]], axis=1)
        lc = LineCollection(seg, cmap=speed_map, lw=3.2, zorder=3, capstyle='round')
        lc.set_array(0.5 * (best.v[:-1] + best.v[1:]))
        lc.set_clim(0, m.car.v_top)
        ax.add_collection(lc)
        for x, y, a, b_ in sc.get('things', ()):
            ax.plot(x, y, 'o', ms=9, color='#dc3c3d', mec='white', mew=2, zorder=5)
            ax.annotate('person, %.0f s' % (b_ - a), (x, y), (6, 8), textcoords='offset points', color=ink, fontsize=9)
        ax.plot(*sc['start'], 's', ms=8, color=ink, mec='white', mew=2, zorder=5)
        ax.plot(*sc['goal'], '*', ms=15, color=ink, mec='white', mew=1.5, zorder=5)
        ax.annotate('start', sc['start'], (7, -12), textcoords='offset points', color=ink, fontsize=9)
        ax.annotate('goal', sc['goal'], (8, -12), textcoords='offset points', color=ink, fontsize=9)
        ax.set_aspect('equal')
        ax.set_anchor('W')
        ax.set_xlim(0, w)
        ax.set_ylim(0, h)
        alt = ', '.join('%s %.1f s' % (p.name, p.time) for p in r['plans'] if p is not best)
        ax.set_title('%s - %s' % (sc['name'], sc['what']), loc='left', color=ink, fontsize=11, fontweight='bold')
        ax.set_xlabel('chosen: %s, planned %.1f s, driven %.1f s%s' % (best.name, best.time, r['drives'][0]['time'],
                                                                      ('     others: ' + alt) if alt else ''),
                      color=ink2, fontsize=9, loc='left')
        ax.tick_params(colors=ink2, labelsize=8)
        for s in ax.spines.values():
            s.set_color('#cccccc')
        cb = fig.colorbar(lc, ax=ax, fraction=0.025, pad=0.01)
        cb.set_label('planned speed, m/s', color=ink2, fontsize=8)
        cb.ax.tick_params(colors=ink2, labelsize=8)
        cb.outline.set_visible(False)
        # speed along the path: plan against the simulated drive
        tr = r['drives'][0]['trace']
        along = np.concatenate([[0], np.cumsum(np.hypot(np.diff(tr[:, 1]), np.diff(tr[:, 2])))])
        bx.plot(best.s, best.v, color='#257de0', lw=2, label='planned')
        bx.plot(along, tr[:, 3], color='#f47230', lw=2, label='driven (simulated)')
        bx.set_ylim(0, m.car.v_top * 1.12)
        bx.set_xlim(0, max(best.s[-1], along[-1]))
        bx.set_xlabel('distance along the path, m', color=ink2, fontsize=9)
        bx.set_ylabel('speed, m/s', color=ink2, fontsize=9)
        bx.grid(color='#e6e6e6', lw=0.8)
        bx.tick_params(colors=ink2, labelsize=8)
        for side in ('top', 'right'):
            bx.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            bx.spines[side].set_color('#cccccc')
        bx.legend(frameon=False, fontsize=9, labelcolor=ink, loc='lower center', ncol=2)
    key = [Patch(fc='#ffffff', ec='#cccccc', label='pavement'), Patch(fc='#dfe9d6', ec='#cccccc', label='soft grass'), Patch(fc='#ece6d8', ec='#cccccc', label='firm grass'),
           Patch(fc='#8f8f8f', label='blocked'),
           Line2D([], [], color='#1757ac', lw=3.2, label='chosen path (colour = speed)'),
           Line2D([], [], color='#f47230', lw=1.2, ls=(0, (4, 3)), label='other widenings tried')]
    fig.legend(handles=key, loc='upper center', ncol=6, frameon=False, fontsize=10, labelcolor=ink,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle('Navigator on simulated maps (no real data): route, speed plan, simulated drive',
                 x=0.01, y=1.02, ha='left', color=ink, fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(path, dpi=110, bbox_inches='tight', facecolor='white')
    print('picture: %s' % path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seeds', type=int, default=1)
    ap.add_argument('--no-picture', action='store_true')
    ap.add_argument('--out', default='nav_sim.png')
    a = ap.parse_args()
    car = nc.Car()
    print('car: wheelbase %.3f m, tightest turn %.2f m, top %.1f m/s, grip %.1f m/s2, accel %.1f, brake %.1f  (grip, '
          'accel, brake and size are ESTIMATES)' % (car.wheelbase, car.min_turn_radius, car.v_top, car.a_lat,
                                                    car.a_acc, car.a_brake))
    results = [run(sc, a.seeds) for sc in scenarios(car)]
    bad = table(results)
    stress(results)
    if not a.no_picture:
        try:
            picture(results, a.out)
        except ImportError:
            print('no picture: matplotlib is not installed here (the table above is complete)')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
