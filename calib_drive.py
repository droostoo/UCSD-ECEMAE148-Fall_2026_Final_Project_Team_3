#!/usr/bin/env python3
"""
Odometry calibration driver for the robocar (VESC + NMEA GPS).

It drives simple, exactly repeatable manoeuvres (constant motor speed, constant
steering) and logs VESC telemetry and GPS together, so calib_fit.py can work
out the vesc_odom.yaml numbers.

Run on the Pi (NOT in Docker), in the DonkeyCar venv, with nothing else using
the VESC or the GPS:
    source ~/env/bin/activate
    python3 calib_drive.py

Commands at the prompt:
    s ERPM SEC          straight run, e.g.   s 5000 10
    c SERVO ERPM SEC    circle at a fixed servo value (0..1), e.g.   c 0.3 5000 12
    center VALUE        set the straight-ahead servo value (default 0.5) and move the servo there
    gps                 show the current GPS status
    q                   quit

Ctrl+C during a run stops the car and returns to the prompt.
THE CAR DRIVES ITSELF: open area, spotter, be ready to press Ctrl+C.
"""
import argparse, csv, sys, threading, time

import serial
from pyvesc.VESC import VESC

VESC_PORT = '/dev/serial/by-id/usb-STMicroelectronics_ChibiOS_RT_Virtual_COM_Port_304-if00'
GPS_PORT = '/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0'
MAX_ERPM = 12000        # about 2.4 m/s
MAX_SEC = 30.0
SERVO_MIN, SERVO_MAX = 0.10, 0.90
RAMP_SEC = 1.0          # speed is ramped up over this long
RATE_HZ = 20.0

COLS = ['t', 't_run', 'src', 'run', 'kind', 'cmd_erpm', 'servo', 'rpm', 'tach', 'v_in',
        'gps_valid', 'gps_speed', 'gps_course', 'lat', 'lon', 'fix', 'sats']


def nmea_ok(line):
    """True if the NMEA checksum is correct."""
    if not line.startswith('$') or '*' not in line:
        return False
    body, _, cs = line[1:].partition('*')
    x = 0
    for ch in body:
        x ^= ord(ch)
    try:
        return x == int(cs[:2], 16)
    except ValueError:
        return False


def dm_to_deg(dm, hemi):
    """ddmm.mmmm / dddmm.mmmm -> signed decimal degrees."""
    if not dm:
        return None
    v = float(dm)
    deg = int(v // 100)
    out = deg + (v - deg * 100) / 60.0
    return -out if hemi in ('S', 'W') else out


def parse_rmc(line):
    """-> dict(valid, speed m/s, course deg, lat, lon) or None."""
    f = line.split('*')[0].split(',')
    if len(f) < 9 or not f[0].endswith('RMC'):
        return None
    valid = f[2] == 'A'
    return {
        'valid': valid,
        'speed': float(f[7]) * 0.514444 if f[7] else None,
        'course': float(f[8]) if f[8] else None,
        'lat': dm_to_deg(f[3], f[4]),
        'lon': dm_to_deg(f[5], f[6]),
    }


def parse_gga(line):
    """-> (fix quality, satellites) or None."""
    f = line.split('*')[0].split(',')
    if len(f) < 8 or not f[0].endswith('GGA'):
        return None
    return (int(f[6]) if f[6] else 0, int(f[7]) if f[7] else 0)


class Logger:
    def __init__(self, path):
        self.f = open(path, 'w', newline='')
        self.w = csv.DictWriter(self.f, fieldnames=COLS)
        self.w.writeheader()
        self.lock = threading.Lock()

    def row(self, **kw):
        with self.lock:
            self.w.writerow({k: ('' if kw.get(k) is None else kw.get(k)) for k in COLS})

    def close(self):
        with self.lock:
            self.f.flush()
            self.f.close()


class State:
    """Shared between the main loop and the GPS thread."""
    def __init__(self):
        self.run = 0
        self.kind = 'idle'
        self.t_start = None
        self.fix, self.sats = 0, 0
        self.last = None        # last RMC dict
        self.last_t = 0.0
        self.stop = False


def gps_thread(port, st, log):
    try:
        s = serial.Serial(port, 115200, timeout=1)
    except Exception as e:
        print(f'\n[GPS] could not open {port}: {e}')
        return
    while not st.stop:
        try:
            line = s.readline().decode('ascii', errors='ignore').strip()
        except Exception:
            continue
        if not nmea_ok(line):
            continue
        g = parse_gga(line)
        if g:
            st.fix, st.sats = g
            continue
        r = parse_rmc(line)
        if r:
            now = time.time()
            st.last, st.last_t = r, now
            log.row(t=f'{now:.3f}',
                    t_run=(f'{now - st.t_start:.3f}' if st.t_start else ''),
                    src='gps', run=st.run, kind=st.kind,
                    gps_valid=int(r['valid']), gps_speed=r['speed'], gps_course=r['course'],
                    lat=r['lat'], lon=r['lon'], fix=st.fix, sats=st.sats)
    s.close()


def gps_status(st):
    age = time.time() - st.last_t if st.last_t else None
    if age is None or age > 3:
        return 'GPS: NO DATA (check the port / cable)'
    r = st.last
    q = {0: 'NO FIX', 1: 'GPS fix', 2: 'DGPS', 4: 'RTK fixed', 5: 'RTK float'}.get(st.fix, f'quality {st.fix}')
    sp = f"{r['speed']:.2f} m/s" if r['speed'] is not None else '-'
    return f"GPS: {q}, {st.sats} satellites, speed {sp}, valid={r['valid']}"


def connect_vesc(port):
    for attempt in range(3):
        try:
            return VESC(port)
        except Exception as e:
            print('VESC connect retry:', e)
            time.sleep(1)
    sys.exit('Could not connect to the VESC (battery connected? nothing else using it?)')


def read_vesc(v):
    try:
        return v.get_measurements()
    except Exception:
        return None


def stop_car(v, center):
    try:
        v.set_rpm(0)            # brake to a stop
        time.sleep(0.7)
        v.set_current(0)        # then release the motor
        v.set_servo(center)
    except Exception as e:
        print('stop error:', e)


def do_run(v, st, log, kind, erpm, servo, sec, center):
    st.run += 1
    st.kind = kind
    st.t_start = time.time()
    period = 1.0 / RATE_HZ
    rpms, speeds, tach0, tach1 = [], [], None, None
    print(f'Run {st.run}: {kind}, {erpm} eRPM, servo {servo:.3f}, {sec:.0f} s   (Ctrl+C = stop)')
    try:
        v.set_servo(servo)
        time.sleep(0.3)                     # let the wheels reach the angle
        st.t_start = time.time()
        while True:
            t = time.time() - st.t_start
            if t >= sec:
                break
            target = int(erpm * min(1.0, t / RAMP_SEC))
            v.set_rpm(target)
            v.set_servo(servo)
            m = read_vesc(v)
            now = time.time()
            if m is not None:
                log.row(t=f'{now:.3f}', t_run=f'{now - st.t_start:.3f}', src='vesc', run=st.run,
                        kind=kind, cmd_erpm=target, servo=servo, rpm=m.rpm, tach=m.tachometer,
                        v_in=m.v_in)
                if t > RAMP_SEC + 1.0:
                    rpms.append(m.rpm)
                    tach0 = m.tachometer if tach0 is None else tach0
                    tach1 = m.tachometer
                    if st.last and st.last['valid'] and st.last['speed'] is not None \
                            and time.time() - st.last_t < 1.5:
                        speeds.append(st.last['speed'])
            left = period - (time.time() - st.t_start - t)
            if left > 0:
                time.sleep(left)
    except KeyboardInterrupt:
        print('\nStopped by Ctrl+C')
    finally:
        stop_car(v, center)
        st.kind = 'idle'
        st.t_start = None
    if rpms:
        msg = f'  mean rpm {sum(rpms) / len(rpms):.0f}'
        if speeds:
            msg += f', GPS speed about {sum(speeds) / len(speeds):.2f} m/s'
        if tach0 is not None:
            msg += f', tachometer +{tach1 - tach0:.0f}'
        print(msg)
    print('  ' + gps_status(st))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vesc', default=VESC_PORT)
    ap.add_argument('--gps', default=GPS_PORT)
    ap.add_argument('--center', type=float, default=0.5, help='straight-ahead servo value')
    ap.add_argument('--out', default=time.strftime('calib_%Y%m%d_%H%M%S.csv'))
    a = ap.parse_args()

    log = Logger(a.out)
    st = State()
    th = threading.Thread(target=gps_thread, args=(a.gps, st, log), daemon=True)
    th.start()
    v = connect_vesc(a.vesc)
    center = a.center
    v.set_servo(center)
    time.sleep(1.5)
    print(__doc__)
    print(f'Logging to {a.out}')
    print(gps_status(st))
    try:
        while True:
            try:
                parts = input('calib> ').split()
            except EOFError:
                break
            except KeyboardInterrupt:
                print()
                continue
            if not parts:
                continue
            c = parts[0].lower()
            try:
                if c == 'q':
                    break
                elif c == 'gps':
                    print(gps_status(st))
                elif c == 'center':
                    val = float(parts[1])
                    if not SERVO_MIN <= val <= SERVO_MAX:
                        print(f'servo must be between {SERVO_MIN} and {SERVO_MAX}')
                        continue
                    center = val
                    v.set_servo(center)
                    print(f'straight-ahead servo value is now {center}')
                elif c in ('s', 'c'):
                    if c == 's':
                        erpm, sec, servo, kind = int(parts[1]), float(parts[2]), center, 'straight'
                    else:
                        servo, erpm, sec, kind = float(parts[1]), int(parts[2]), float(parts[3]), 'circle'
                    if not 0 < abs(erpm) <= MAX_ERPM:
                        print(f'ERPM must be between 1 and {MAX_ERPM}')
                    elif not 0 < sec <= MAX_SEC:
                        print(f'SEC must be between 0 and {MAX_SEC:.0f}')
                    elif not SERVO_MIN <= servo <= SERVO_MAX:
                        print(f'servo must be between {SERVO_MIN} and {SERVO_MAX}')
                    else:
                        if st.fix == 0:
                            print('WARNING: no GPS fix - this run will have no GPS reference')
                        do_run(v, st, log, kind, erpm, servo, sec, center)
                else:
                    print('commands: s ERPM SEC | c SERVO ERPM SEC | center VALUE | gps | q')
            except (IndexError, ValueError):
                print('could not read that - examples:  s 5000 10    c 0.3 5000 12    center 0.52')
    finally:
        stop_car(v, center)
        st.stop = True
        try:
            v.stop_heartbeat()
        except Exception:
            pass
        time.sleep(1.2)
        log.close()
        print(f'Saved {a.out}')


if __name__ == '__main__':
    main()
