#!/usr/bin/env python3
"""
Works out the vesc_odom.yaml numbers from a calib_drive.py log.

    python3 calib_fit.py calib_XXXX.csv --wheelbase 0.26

--wheelbase   front-axle centre to rear-axle centre, metres (measure it!)
--radius      optional tape-measured circle radius for a run, e.g. --radius 7=0.93
              (repeat for several runs). Used instead of the GPS-derived radius.
--settle      seconds to skip at the start of each run (default 2.5)

Needs only the Python standard library.
"""
import argparse, csv, math
from collections import defaultdict

CLASS_GAIN, CLASS_OFFSET = 4921.82, 93.59


def linfit(xs, ys):
    """Least-squares y = a*x + b. -> a, b"""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None, None
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return a, my - a * mx


def unwrap_deg(vals):
    out = [vals[0]]
    for v in vals[1:]:
        d = (v - out[-1] + 180.0) % 360.0 - 180.0
        out.append(out[-1] + d)
    return out


def fnum(s):
    return float(s) if s not in ('', None) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('log')
    ap.add_argument('--wheelbase', type=float, required=True)
    ap.add_argument('--radius', action='append', default=[])
    ap.add_argument('--settle', type=float, default=2.5)
    ap.add_argument('--exclude', default='', help='runs to ignore, e.g. 11,14')
    a = ap.parse_args()
    L = a.wheelbase
    excl = {int(x) for x in a.exclude.replace(' ', '').split(',') if x}
    tape = {}
    for item in a.radius:
        k, _, val = item.partition('=')
        tape[int(k)] = float(val)

    runs = defaultdict(lambda: {'vesc': [], 'gps': [], 'kind': None})
    for r in csv.DictReader(open(a.log)):
        run = int(r['run'] or 0)
        if run == 0 or r['t_run'] == '' or run in excl:
            continue
        runs[run]['kind'] = r['kind']
        runs[run][r['src']].append(r)

    straights, circles = [], []
    for rid in sorted(runs):
        R = runs[rid]
        ve = [(float(x['t_run']), float(x['rpm']), float(x['tach']), float(x['servo']))
              for x in R['vesc'] if x['rpm'] != '']
        if not ve:
            continue
        dur = ve[-1][0]
        lo, hi = a.settle, dur - 0.3
        vw = [x for x in ve if lo <= x[0] <= hi]
        gw = [(float(x['t_run']), fnum(x['gps_speed']), fnum(x['gps_course']))
              for x in R['gps'] if x['gps_valid'] == '1' and lo <= float(x['t_run']) <= hi]
        if len(vw) < 5:
            print(f'run {rid}: too short after the settle time - skipped')
            continue
        rpm = sum(x[1] for x in vw) / len(vw)
        servo = vw[0][3]
        dt = vw[-1][0] - vw[0][0]
        dtach = vw[-1][2] - vw[0][2]
        sp = [g[1] for g in gw if g[1] is not None]
        gspeed = sum(sp) / len(sp) if sp else None
        info = dict(run=rid, rpm=rpm, servo=servo, dt=dt, dtach=dtach, gspeed=gspeed, n=len(sp))
        if R['kind'] == 'straight':
            straights.append(info)
        else:
            cs = [(g[0], g[2]) for g in gw if g[2] is not None and g[1] is not None and g[1] > 0.3]
            info['omega'] = None
            if len(cs) >= 4:
                un = unwrap_deg([c[1] for c in cs])
                slope, _ = linfit([c[0] for c in cs], un)      # deg/s, + = clockwise
                info['omega'] = math.radians(slope) if slope is not None else None
                info['turned'] = un[-1] - un[0]
            circles.append(info)

    # ---------------- speed ----------------
    print('=== Straight runs: motor speed vs GPS speed ===')
    print(' run    eRPM   GPS m/s  samples  counts/m')
    pts = []
    for s in straights:
        if s['rpm'] < 0:
            print(f"{s['run']:4d} {s['rpm']:7.0f}      -        -       -     (reverse - not used)")
            continue
        if s['gspeed'] is None or s['n'] < 3:
            print(f"{s['run']:4d} {s['rpm']:7.0f}      -        {s['n']}       -     (not enough GPS)")
            continue
        cpm = s['dtach'] / (s['gspeed'] * s['dt']) if s['gspeed'] > 0.2 else float('nan')
        print(f"{s['run']:4d} {s['rpm']:7.0f}   {s['gspeed']:6.3f}    {s['n']:3d}    {cpm:7.1f}")
        if s['gspeed'] > 0.2:
            pts.append((s['gspeed'], s['rpm'], cpm))
    gain, offset = CLASS_GAIN, CLASS_OFFSET
    fitted = False
    if len({round(p[1], -2) for p in pts}) >= 2:
        g, o = linfit([p[0] for p in pts], [p[1] for p in pts])
        if g:
            gain, offset, fitted = g, o, True
            res = [p[1] - (g * p[0] + o) for p in pts]
            rms = math.sqrt(sum(r * r for r in res) / len(res))
            print(f'\nFit: eRPM = {gain:.2f} * speed + {offset:.2f}    (rms error {rms:.0f} eRPM = {rms / gain:.3f} m/s)')
    elif pts:
        gain = sum(p[1] for p in pts) / sum(p[0] for p in pts)
        offset, fitted = 0.0, True
        print(f'\nOnly one speed driven: gain = {gain:.2f}, offset set to 0. Drive 3-4 different speeds for a proper fit.')
    else:
        print('\nNo usable straight runs - keeping the class values for speed.')
    if pts:
        cpms = [p[2] for p in pts if p[2] == p[2]]
        if cpms:
            print(f'Tachometer: {sum(cpms) / len(cpms):.1f} counts per metre  '
                  f'(expected from the gain: {gain / 10:.1f})')
    print(f'Class values for comparison: gain {CLASS_GAIN}, offset {CLASS_OFFSET}')

    # ---------------- steering ----------------
    print('\n=== Circle runs: steering ===')
    print(' run  servo   speed m/s  turned deg  radius m   source   steer deg (+ = left)')
    spts = []
    for c in circles:
        v = (c['rpm'] - offset) / gain            # rear-axle speed from the motor, not the antenna
        kappa = None
        src = 'GPS'
        if c['omega'] is not None and abs(v) > 0.2:
            kappa = -c['omega'] / v                # course rises clockwise; ROS angles are + to the left
        if c['run'] in tape:
            sign = 1.0 if (kappa is None or kappa >= 0) else -1.0
            if kappa is None:
                print(f"run {c['run']}: tape radius given but no GPS turn direction - assuming left; "
                      f"negate the result if it was a right turn")
            kappa, src = sign / tape[c['run']], 'tape'
        if kappa is None:
            print(f"{c['run']:4d}  {c['servo']:.3f}   {v:6.2f}        -          -        -      (not enough GPS course data)")
            continue
        delta = math.atan(L * kappa)
        turned = c.get('turned', float('nan'))
        print(f"{c['run']:4d}  {c['servo']:.3f}   {v:6.2f}     {turned:7.0f}    {1 / abs(kappa):6.2f}    {src:5s}   {math.degrees(delta):+7.1f}")
        spts.append((delta, c['servo']))
    for s in straights:                            # straight runs anchor steer = 0
        if s['rpm'] < 0:
            continue
        spts.append((0.0, s['servo']))
    sg = so = None
    if len({round(p[1], 3) for p in spts}) >= 2 and any(abs(p[0]) > 0.02 for p in spts):
        sg, so = linfit([p[0] for p in spts], [p[1] for p in spts])
        if sg:
            res = [p[1] - (sg * p[0] + so) for p in spts]
            rms = math.sqrt(sum(r * r for r in res) / len(res))
            print(f'\nFit: servo = {sg:.4f} * steering_angle + {so:.4f}    (rms error {rms:.3f} servo units = {math.degrees(rms / abs(sg)):.1f} deg)')
            print(f'Steering range for servo 0.15-0.85: {math.degrees((0.15 - so) / sg):+.1f} to {math.degrees((0.85 - so) / sg):+.1f} deg')
    else:
        print('\nNot enough circle runs for a steering fit (need circles at 2+ servo values).')

    # ---------------- result ----------------
    print('\n=== Values for vesc_odom.yaml ===')
    print(f'    speed_to_erpm_gain: {gain:.2f}' + ('' if fitted else '      # class value, not calibrated'))
    print(f'    speed_to_erpm_offset: {offset:.2f}' + ('' if fitted else '      # class value, not calibrated'))
    if sg:
        print(f'    steering_angle_to_servo_gain: {sg:.4f}')
        print(f'    steering_angle_to_servo_offset: {so:.4f}')
    else:
        print('    steering_angle_to_servo_gain / offset: not calibrated yet')
    print(f'    wheelbase: {L}')


if __name__ == '__main__':
    main()
