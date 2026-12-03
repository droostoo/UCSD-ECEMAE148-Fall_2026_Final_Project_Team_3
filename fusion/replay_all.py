#!/usr/bin/env python3
"""
replay_all.py - run every replay of a recorded drive at the same time, then compare.

    python3 /home/projects/final_project/fusion/replay_all.py

Each replay runs in its own ROS domain (a separate, isolated ROS network on the
same computer), so they can't see each other's topics. All of them play the
recording at normal speed, so the whole set takes about as long as the drive did.
Nothing is sent to the car. The car's launch (godspeed) can stay stopped.

Options:
    --bag DIR       recording folder (default /home/projects/bags/apartment_dec02)
    --only A B ...  run only these (names from the list below)
    --jobs N        how many to run at once (default: all). Use 3 if the Pi is overloaded
    --wheel-fit     run the corrected-wheels set instead: the wheel model saved by
                    fit_wheels.py, on its own and under each kind of SLAM
    --gps           outdoor recording: replay the GPS fusion with the current settings,
                    with the raw wheels and with the wheel model, then run gps_report.py on each
                    (default recording /home/projects/bags/outdoor_dec02). If the recording
                    holds /imu/data (made with godspeed imu:=true), a third replay takes the
                    turn rate from the gyroscope
    A recording that holds /imu/data (made with godspeed imu:=true) gets the gyroscope set
    by itself: wheels only, wheels + gyroscope, SLAM on each, SLAM held tighter and looser
    to the gyroscope's heading, and SLAM + Kalman filter + gyroscope. Only those runs are
    compared at the end.
    --repeat N      run every SLAM setup N times (slam_toolbox is not exactly repeatable,
                    so repeats show how much is chance). Names get _r1, _r2, ...
    --list          show the runs and stop

Results: /home/projects/replays/<name>/ (trajectory.csv, map.png, launch.log) and the
comparison table printed at the end.
"""
import argparse
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))
LAUNCH = os.path.join(HERE, 'replay.launch.py')
ROOT = '/home/projects/replays'
FIRST_DOMAIN = 60          # replays use ROS domains 60, 61, ... (the car normally uses 0)

# name -> replay.launch.py arguments
RUNS = [
    ('wheels',       {'setup': 'wheels'}),
    ('slam_basic',   {'setup': 'slam'}),
    ('slam_tuned',   {'setup': 'slam', 'slam_profile': 'tuned'}),
    ('slam_nofloor', {'setup': 'slam', 'floor_filter': 'false'}),
    ('slam_ekf',     {'setup': 'slam_ekf'}),
    ('slam_yaw115',  {'setup': 'slam', 'yaw_rate_scale': '1.15'}),
]


# with --wheel-fit: the fitted wheel model on its own, then under each kind of SLAM
FIT_RUNS = [
    ('wheels_fit',         {'setup': 'wheels'}),
    ('slam_basic_fit',     {'setup': 'slam'}),
    ('slam_tuned_fit',     {'setup': 'slam', 'slam_profile': 'tuned'}),
    ('slam_ekf_fit',       {'setup': 'slam_ekf'}),
    ('slam_ekf_tuned_fit', {'setup': 'slam_ekf', 'slam_profile': 'tuned'}),
]


# with --gps: the GPS fusion on an outdoor recording, raw wheels and corrected wheels
GPS_RUNS = [
    ('gps_raw_wheels',       {'setup': 'gps', 'wheel_model': 'false'}),
    ('gps_corrected_wheels', {'setup': 'gps', 'wheel_model': 'true'}),
]
# indoor recording that holds /imu/data: what the gyroscope changes, alone and under SLAM.
# All with the wheel model on, as on the car.
IMU_RUNS = [
    ('wheels_only',     {'setup': 'wheels', 'wheel_model': 'true'}),
    ('gyro',            {'setup': 'wheels', 'wheel_model': 'true', 'imu': 'true'}),
    ('slam_wheels',     {'setup': 'slam', 'wheel_model': 'true'}),
    ('slam_gyro',       {'setup': 'slam', 'wheel_model': 'true', 'imu': 'true'}),
    ('slam_gyro_tight', {'setup': 'slam', 'wheel_model': 'true', 'imu': 'true', 'slam_profile': 'tight'}),
    ('slam_gyro_loose', {'setup': 'slam', 'wheel_model': 'true', 'imu': 'true', 'slam_profile': 'loose'}),
    ('slam_ekf_gyro',   {'setup': 'slam_ekf', 'wheel_model': 'true', 'imu': 'true'}),
]

# added to GPS_RUNS when the recording holds /imu/data
GPS_IMU_RUN = ('gps_imu', {'setup': 'gps', 'wheel_model': 'true', 'imu': 'true'})
IMU_TOPIC = '/imu/data'


def read_wheel_fit(root):
    """The three numbers saved by fit_wheels.py."""
    path = os.path.join(root, 'wheel_fit.yaml')
    if not os.path.exists(path):
        sys.exit(f'{path} not found. Run fit_wheels.py first.')
    vals = {}
    for line in open(path):
        if ':' in line:
            k, v = line.split(':', 1)
            vals[k.strip()] = str(float(v))
    return {k: vals[k] for k in ('yaw_rate_scale', 'yaw_trim_per_m', 'speed_scale')}


def expand(runs, repeat):
    """Repeat the SLAM runs; wheels-only runs are exactly repeatable, so once is enough."""
    out = []
    for name, args in runs:
        if repeat > 1 and args['setup'] != 'wheels':
            out += [(f'{name}_r{i}', args) for i in range(1, repeat + 1)]
        else:
            out.append((name, args))
    return out


def bag_has_topic(bag, topic):
    try:
        import yaml
        with open(os.path.join(bag, 'metadata.yaml')) as f:
            info = yaml.safe_load(f)['rosbag2_bagfile_information']
        return any(t['topic_metadata']['name'] == topic for t in info['topics_with_message_count'])
    except Exception:
        return False


def bag_duration_s(bag):
    """Length of the recording from its metadata.yaml, or None."""
    try:
        import yaml
        with open(os.path.join(bag, 'metadata.yaml')) as f:
            info = yaml.safe_load(f)['rosbag2_bagfile_information']
        return info['duration']['nanoseconds'] / 1e9
    except Exception:
        return None


def rows_in(path):
    try:
        with open(path) as f:
            return max(sum(1 for _ in f) - 1, 0)
    except OSError:
        return 0


def log_problem(path, lines=12):
    """The first error in a launch log plus its last few lines."""
    try:
        text = open(path, errors='replace').read().splitlines()
    except OSError:
        return ['(no log file)']
    first = next((i for i, l in enumerate(text)
                  if 'Traceback' in l or '[ERROR]' in l or 'Error' in l), None)
    out = text[first:first + lines] if first is not None else []
    tail = text[-lines:]
    return out + (['...'] if out and tail else []) + [l for l in tail if l not in out]


def start(name, args, bag, domain, root):
    out = os.path.join(root, name)
    os.makedirs(out, exist_ok=True)
    for old in ('trajectory.csv', 'map.png', 'map_stats.txt'):
        try:
            os.remove(os.path.join(out, old))
        except OSError:
            pass
    env = dict(os.environ, ROS_DOMAIN_ID=str(domain),
               ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST')   # keep replay traffic off the Wi-Fi
    env.pop('ROS_LOCALHOST_ONLY', None)
    cmd = ['ros2', 'launch', LAUNCH, f'bag:={bag}', f'name:={name}', 'foxglove:=false']
    cmd += [f'{k}:={v}' for k, v in args.items()]
    log = open(os.path.join(out, 'launch.log'), 'w')
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)
    return {'name': name, 'proc': proc, 'log': log, 'out': out, 'domain': domain,
            't0': time.monotonic(), 'code': None}


def stop(run, sig=signal.SIGINT):
    try:
        os.killpg(run['proc'].pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', default=None)
    ap.add_argument('--gps', action='store_true')
    ap.add_argument('--only', nargs='+')
    ap.add_argument('--jobs', type=int, default=0)
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--timeout', type=float, default=0.0, help='s per run (default: drive + 120)')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--wheel-fit', action='store_true')
    ap.add_argument('--repeat', type=int, default=1)
    a = ap.parse_args()

    if a.bag is None:
        a.bag = '/home/projects/bags/outdoor_dec02' if a.gps else '/home/projects/bags/apartment_dec02'
    base = RUNS
    imu_set = False
    if a.gps:
        base = GPS_RUNS + ([GPS_IMU_RUN] if bag_has_topic(a.bag, IMU_TOPIC) else [])
    elif a.wheel_fit:
        fit = read_wheel_fit(a.root)
        base = [(n, dict(args, **fit)) for n, args in FIT_RUNS]
        print('Wheel model: ' + ', '.join(f'{k} {v}' for k, v in fit.items()))
    elif bag_has_topic(a.bag, IMU_TOPIC):
        base, imu_set = IMU_RUNS, True
        print('This recording holds gyroscope data: running the gyroscope set.')
    if a.only:
        unknown = [n for n in a.only if n not in dict(base)]
        if unknown:
            sys.exit(f'Unknown run(s): {", ".join(unknown)}. Use --list to see the names.')
        base = [(n, args) for n, args in base if n in a.only]
    runs = expand(base, max(a.repeat, 1))
    known = dict(runs)
    if a.list:
        for name, args in runs:
            print(f'{name:22s} ' + ' '.join(f'{k}:={v}' for k, v in args.items()))
        return
    names = [n for n, _ in runs]
    bad = []
    if bad:
        sys.exit(f'Unknown run(s): {", ".join(bad)}. Use --list to see the names.')
    if not os.path.isdir(a.bag):
        sys.exit(f'Recording not found: {a.bag}')
    length = bag_duration_s(a.bag)
    timeout = a.timeout or ((length or 600.0) + 120.0)
    jobs = a.jobs or len(names)
    print(f'Recording: {a.bag}' + (f' ({length:.0f} s)' if length else ' (length unknown)'))
    rounds = -(-len(names) // jobs)
    print(f'Running {len(names)} replays, {jobs} at a time: about '
          f'{rounds * ((length or 0) + 25) / 60:.0f} minutes. Ctrl-C stops them all.\n')
    if not a.gps:
        # what the car itself worked out during the drive, straight from the recording
        live = subprocess.run([sys.executable, os.path.join(HERE, 'live_from_bag.py'),
                               '--bag', a.bag, '--root', a.root], capture_output=True, text=True)
        print((live.stdout.strip() or 'live result: could not be read from the recording ('
               + (live.stderr.strip().splitlines() or ['no message'])[-1] + ')') + '\n')

    waiting = list(names)
    running, finished = [], []
    peak_load, last_print = 0.0, 0.0
    try:
        while waiting or running:
            while waiting and len(running) < jobs:
                name = waiting.pop(0)
                running.append(start(name, known[name], a.bag,
                                     FIRST_DOMAIN + names.index(name), a.root))
            time.sleep(1.0)
            now = time.monotonic()
            for run in list(running):
                code = run['proc'].poll()
                if code is None and now - run['t0'] > timeout:
                    stop(run)
                    time.sleep(3.0)
                    stop(run, signal.SIGKILL)
                    code = 'timeout'
                if code is not None:
                    run['code'] = code
                    run['log'].close()
                    running.remove(run)
                    finished.append(run)
            peak_load = max(peak_load, os.getloadavg()[0])
            if now - last_print >= 20.0 and running:
                last_print = now
                state = ', '.join(f'{r["name"]} {now - r["t0"]:.0f}s' for r in running)
                print(f'  running: {state} | done: {len(finished)} | waiting: {len(waiting)} | '
                      f'load {os.getloadavg()[0]:.1f}', flush=True)
    except KeyboardInterrupt:
        print('\nStopping all replays ...')
        for run in running:
            stop(run)
        time.sleep(3.0)
        for run in running:
            stop(run, signal.SIGKILL)
        sys.exit(1)

    print()
    good = []
    for run in sorted(finished, key=lambda r: names.index(r['name'])):
        rows = rows_in(os.path.join(run['out'], 'trajectory.csv'))
        ok = rows >= 50
        print(f'{"OK    " if ok else "FAILED"} {run["name"]:22s} {rows:5d} positions'
              + ('  (stopped: took too long)' if run['code'] == 'timeout' else ''))
        if ok:
            good.append(run['name'])
        else:
            for line in log_problem(os.path.join(run['out'], 'launch.log')):
                print('         | ' + line)
            print(f'         full log: {os.path.join(run["out"], "launch.log")}')
    cores = os.cpu_count() or 4
    print(f'\nHighest load: {peak_load:.1f} on {cores} cores.'
          + (f' That is overloaded: slam_toolbox may have skipped scans. '
             f'Run again with --jobs {max(jobs - 1, 1)} before trusting the SLAM results.'
             if peak_load > cores * 1.5 else ''))
    if good and a.gps:
        for name in good:
            print(f'\n================ {name}: ' + ' '.join(f'{k}={v}' for k, v in known[name].items()) + ' ================')
            sys.stdout.flush()
            subprocess.run([sys.executable, os.path.join(HERE, 'gps_report.py'),
                            os.path.join(a.root, name, 'bag')])
    elif good:
        print()
        sys.argv = ['compare_runs.py', '--root', a.root]      # every run on disk, old and new
        if imu_set:                                           # only this recording's runs
            sys.argv += [n for n in ['live'] + good if os.path.isdir(os.path.join(a.root, n))]
        sys.path.insert(0, HERE)
        import compare_runs
        compare_runs.main()
    else:
        print('\nNo replay produced results. The first FAILED block above shows why.')
        sys.exit(1)


if __name__ == '__main__':
    main()
