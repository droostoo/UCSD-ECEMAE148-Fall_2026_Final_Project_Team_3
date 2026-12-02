#!/usr/bin/env python3
"""
sensor_diag.py - find out what the OAK-D Lite and the LiDAR can actually give us.

Run inside the robot's Docker container, with every other launch stopped
(the sensors can only be opened by one program at a time):

    python3 sensor_diag.py

It prints a report and saves it as sensor_report.txt (plus oak_rgb.jpg and
oak_depth.png if OpenCV is available). Nothing is changed on the car and
nothing moves.

Options:
    --lidar-port /dev/lidar   serial port of the LiDAR
    --secs 4                  seconds to sample each sensor
    --skip-lidar --skip-oak --skip-ros
    --selftest                check the LiDAR parser against synthetic data (no hardware)
"""
import argparse
import math
import os
import shutil
import statistics
import subprocess
import sys
import time

OUT = []


def say(s=''):
    print(s, flush=True)
    OUT.append(str(s))


def section(title):
    say()
    say('=' * 72)
    say(title)
    say('=' * 72)


def attempt(label, fn):
    """Run fn, print 'label: result', never crash."""
    try:
        v = fn()
        say(f'{label}: {v}')
        return v
    except Exception as e:  # noqa: BLE001 - diagnostics must keep going
        say(f'{label}: [not available: {type(e).__name__}: {e}]')
        return None


def run(cmd, timeout=20):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return f'[failed: {e}]'


# --------------------------------------------------------------------------
# System
# --------------------------------------------------------------------------

def system_report():
    section('1. SYSTEM')
    say(f'host: {os.uname().nodename}   in docker: {os.path.exists("/.dockerenv")}')
    say(f'python: {sys.version.split()[0]}   cpu cores: {os.cpu_count()}')
    try:
        mem = {l.split(":")[0]: int(l.split()[1]) for l in open('/proc/meminfo') if ':' in l}
        say(f'memory: {mem["MemTotal"] // 1024} MB total, {mem["MemAvailable"] // 1024} MB free')
    except Exception:  # noqa: BLE001
        pass
    try:
        t = int(open('/sys/class/thermal/thermal_zone0/temp').read()) / 1000
        say(f'cpu temperature: {t:.0f} C')
    except Exception:  # noqa: BLE001
        pass
    say('stable device names:')
    say(run('ls -l /dev/lidar /dev/gps /dev/vesc /dev/arduino 2>&1'))
    if shutil.which('lsusb'):
        say('usb devices:')
        say(run('lsusb'))


# --------------------------------------------------------------------------
# LiDAR (LD06 / LD19 serial protocol, read directly - no ROS needed)
# --------------------------------------------------------------------------

def _crc_table():
    table = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = ((c << 1) ^ 0x4D) & 0xFF if c & 0x80 else (c << 1) & 0xFF
        table.append(c)
    return table


CRC_TABLE = _crc_table()
PKT_LEN = 47


def crc8(data):
    c = 0
    for b in data:
        c = CRC_TABLE[c ^ b]
    return c


def parse_ld06(buf):
    """bytes -> (packets, crc_failures). Each packet is a dict."""
    packets, bad, i, n = [], 0, 0, len(buf)
    while i + PKT_LEN <= n:
        if buf[i] == 0x54 and buf[i + 1] == 0x2C:
            pkt = buf[i:i + PKT_LEN]
            if crc8(pkt[:-1]) == pkt[-1]:
                speed = pkt[2] | (pkt[3] << 8)            # degrees per second
                start = (pkt[4] | (pkt[5] << 8)) / 100.0  # degrees
                pts = []
                for k in range(12):
                    o = 6 + 3 * k
                    pts.append((pkt[o] | (pkt[o + 1] << 8), pkt[o + 2]))  # (mm, intensity)
                end = (pkt[42] | (pkt[43] << 8)) / 100.0
                packets.append({'speed': speed, 'start': start, 'end': end, 'points': pts})
                i += PKT_LEN
                continue
            bad += 1
        i += 1
    return packets, bad


def summarise_ld06(packets):
    """List of packets -> dict of statistics."""
    angles, dists, intens, steps = [], [], [], []
    for p in packets:
        span = (p['end'] - p['start']) % 360.0
        step = span / 11.0
        steps.append(step)
        for k, (d, it) in enumerate(p['points']):
            angles.append((p['start'] + k * step) % 360.0)
            dists.append(d / 1000.0)
            intens.append(it)
    valid = [(a, d, it) for a, d, it in zip(angles, dists, intens) if d > 0]
    vd = sorted(d for _, d, _ in valid)
    rot_hz = statistics.median(p['speed'] for p in packets) / 360.0
    step = statistics.median(steps)
    pts_per_rev = 360.0 / step if step > 0 else float('nan')
    bins = {int(a) % 360 for a, _, _ in valid}
    sectors = []
    for s in range(8):
        centre = s * 45
        ds = sorted(d for a, d, _ in valid if abs(((a - centre + 180) % 360) - 180) <= 22.5)
        sectors.append((centre, len(ds), ds[0] if ds else None,
                        ds[len(ds) // 2] if ds else None))

    def pct(q):
        return vd[min(len(vd) - 1, int(q * len(vd)))] if vd else float('nan')

    return {
        'points': len(dists), 'valid_frac': len(valid) / max(1, len(dists)),
        'rot_hz': rot_hz, 'angle_step_deg': step, 'pts_per_rev': pts_per_rev,
        'sample_rate': pts_per_rev * rot_hz,
        'range_min': vd[0] if vd else float('nan'), 'range_p50': pct(0.5),
        'range_p95': pct(0.95), 'range_max': vd[-1] if vd else float('nan'),
        'coverage_deg': len(bins),
        'intensity_p50': statistics.median(it for _, _, it in valid) if valid else float('nan'),
        'sectors': sectors,
    }


def lidar_report(port, secs):
    section('2. LIDAR (read straight from the serial port)')
    try:
        import serial
    except ImportError:
        say('pyserial is not installed here. Install it with:  pip install pyserial')
        say('(or run this script where pyserial is available, e.g. the Pi\'s (env)).')
        return
    if not os.path.exists(port):
        say(f'{port} does not exist. Ports present:')
        say(run('ls /dev/ttyUSB* /dev/ttyACM* 2>&1'))
        say('Re-run with  --lidar-port <port>')
        return
    say(f'port: {port} -> {os.path.realpath(port)}')

    def grab(baud, seconds):
        with serial.Serial(port, baud, timeout=0.2) as s:
            s.reset_input_buffer()
            buf, t0 = bytearray(), time.time()
            while time.time() - t0 < seconds:
                buf += s.read(4096)
            return bytes(buf)

    try:
        buf = grab(230400, secs)
    except Exception as e:  # noqa: BLE001
        say(f'could not open the port: {e}')
        say('Is another program (a ROS LiDAR driver) using it? Stop it and re-run.')
        return
    say(f'received {len(buf)} bytes in {secs} s at 230400 baud')
    packets, bad = parse_ld06(buf)
    say(f'LD06/LD19 packets: {len(packets)} good, {bad} failed checksum')

    if len(packets) < 10:
        say('This does NOT look like an LD06/LD19 data stream.')
        say(f'first bytes @230400: {buf[:48].hex(" ")}')
        for baud in (115200, 256000, 460800):
            try:
                b = grab(baud, 1.0)
                say(f'@{baud}: {len(b)} bytes, first: {b[:32].hex(" ")}')
            except Exception as e:  # noqa: BLE001
                say(f'@{baud}: {e}')
        say('-> Send me this section plus the model name printed on the LiDAR.')
        return

    s = summarise_ld06(packets)
    say('protocol: LD06 / LD19 family (LDROBOT)')
    say(f'rotation rate:        {s["rot_hz"]:.1f} Hz  (scans per second)')
    say(f'points per scan:      {s["pts_per_rev"]:.0f}  (one every {s["angle_step_deg"]:.2f} deg)')
    say(f'sample rate:          {s["sample_rate"]:.0f} points/s')
    say(f'points with a return: {100 * s["valid_frac"]:.0f}%  (rest = nothing in range)')
    say(f'angles with a return: {s["coverage_deg"]} of 360 degrees')
    say(f'range seen right now: min {s["range_min"]:.2f} m, median {s["range_p50"]:.2f} m, '
        f'95% {s["range_p95"]:.2f} m, max {s["range_max"]:.2f} m')
    say(f'intensity (0-255):    median {s["intensity_p50"]:.0f}')
    say('nearest object by direction (LiDAR\'s own angles):')
    for centre, n, nearest, med in s['sectors']:
        if n:
            say(f'  {centre:3d} deg: nearest {nearest:5.2f} m, median {med:5.2f} m  ({n} points)')
        else:
            say(f'  {centre:3d} deg: no returns')
    say('Tip: hold a box ~30 cm in FRONT of the car and run again with --skip-oak --skip-ros.')
    say('     The direction that drops to ~0.3 m is where the LiDAR thinks "front" is.')


# --------------------------------------------------------------------------
# OAK-D Lite
# --------------------------------------------------------------------------

def _sock(dai, new, old):
    cbs = dai.CameraBoardSocket
    return getattr(cbs, new, None) or getattr(cbs, old)


def oak_info(dai):
    say(f'depthai library version: {dai.__version__}')
    devs = attempt('devices found', lambda: len(dai.Device.getAllAvailableDevices()))
    if not devs:
        say('No OAK found. Check the USB cable, that no ROS camera driver is running,')
        say('and that the container can see USB devices.')
        return False
    with dai.Device() as dev:
        attempt('device name', dev.getDeviceName)
        attempt('product name', dev.getProductName)
        attempt('device id', lambda: (getattr(dev, 'getDeviceId', None) or dev.getMxId)())
        attempt('USB link speed', lambda: dev.getUsbSpeed().name)
        say('cameras:')
        try:
            for f in dev.getConnectedCameraFeatures():
                sock = getattr(f.socket, 'name', f.socket)
                types = [getattr(t, 'name', str(t)) for t in getattr(f, 'supportedTypes', [])]
                say(f'  {sock}: sensor {f.sensorName}, {f.width}x{f.height}, {types}, '
                    f'autofocus={getattr(f, "hasAutofocus", "?")}')
        except Exception as e:  # noqa: BLE001
            say(f'  [not available: {e}]')
        attempt('IMU chip', lambda: getattr(dev.getConnectedIMU(), 'name', dev.getConnectedIMU()))
        attempt('IR projector / flood light', dev.getIrDrivers)
        attempt('chip temperature (C)', lambda: round(dev.getChipTemperature().average, 1))
        try:
            cal = dev.readCalibration()
            ee = cal.getEepromData()
            say(f'board: {getattr(ee, "boardName", "?")} rev {getattr(ee, "boardRev", "?")} '
                f'product {getattr(ee, "productName", "?")}')
            attempt('stereo baseline (cm)', lambda: round(cal.getBaselineDistance(), 2))
            for label, new, old in (('colour', 'CAM_A', 'RGB'), ('left', 'CAM_B', 'LEFT'),
                                    ('right', 'CAM_C', 'RIGHT')):
                s = _sock(dai, new, old)
                attempt(f'{label} camera horizontal field of view (deg)',
                        lambda s=s: round(cal.getFov(s), 1))
            s = _sock(dai, 'CAM_A', 'RGB')

            def intr():
                m = cal.getCameraIntrinsics(s, 640, 480)
                return f'fx={m[0][0]:.1f} fy={m[1][1]:.1f} cx={m[0][2]:.1f} cy={m[1][2]:.1f}'
            attempt('colour camera intrinsics at 640x480', intr)
        except Exception as e:  # noqa: BLE001
            say(f'calibration: [not available: {e}]')
    say('on-camera processing blocks in this library version:')
    names = sorted(n for n in dir(dai.node) if not n.startswith('_'))
    line = '  '
    for n in names:
        if len(line) + len(n) > 70:
            say(line)
            line = '  '
        line += n + ', '
    say(line.rstrip(', '))
    return True


def _collect(get_rgb, get_depth, secs, running=lambda: True):
    """Count frames for `secs` seconds after the first depth frame arrives."""
    t_wait = time.time()
    last_rgb = last_depth = None
    n_rgb = n_depth = 0
    t0 = None
    while running():
        r, d = get_rgb(), get_depth()
        if r is not None:
            last_rgb = r
            if t0:
                n_rgb += 1
        if d is not None:
            last_depth = d
            if t0 is None:
                t0 = time.time()
            else:
                n_depth += 1
        if r is None and d is None:
            time.sleep(0.002)
        if t0 and time.time() - t0 >= secs:
            break
        if t0 is None and time.time() - t_wait > 15:
            say('no depth frames after 15 s - giving up')
            break
    dt = (time.time() - t0) if t0 else float('nan')
    return last_rgb, last_depth, n_rgb / dt if t0 else 0.0, n_depth / dt if t0 else 0.0


def _stream_v3(dai, secs):
    with dai.Pipeline() as p:
        rgb = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
        left = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
        right = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
        stereo = p.create(dai.node.StereoDepth)
        left.requestFullResolutionOutput().link(stereo.left)
        right.requestFullResolutionOutput().link(stereo.right)
        q_rgb = rgb.requestOutput((640, 480)).createOutputQueue()
        q_depth = stereo.depth.createOutputQueue()
        p.start()
        return _collect(q_rgb.tryGet, q_depth.tryGet, secs, p.isRunning)


def _stream_v2(dai, secs):
    p = dai.Pipeline()
    cam = p.create(dai.node.ColorCamera)
    cam.setBoardSocket(_sock(dai, 'CAM_A', 'RGB'))
    cam.setPreviewSize(640, 480)
    cam.setInterleaved(False)
    xr = p.create(dai.node.XLinkOut)
    xr.setStreamName('rgb')
    cam.preview.link(xr.input)
    ml = p.create(dai.node.MonoCamera)
    mr = p.create(dai.node.MonoCamera)
    ml.setBoardSocket(_sock(dai, 'CAM_B', 'LEFT'))
    mr.setBoardSocket(_sock(dai, 'CAM_C', 'RIGHT'))
    res = dai.MonoCameraProperties.SensorResolution.THE_480_P
    ml.setResolution(res)
    mr.setResolution(res)
    st = p.create(dai.node.StereoDepth)
    ml.out.link(st.left)
    mr.out.link(st.right)
    xd = p.create(dai.node.XLinkOut)
    xd.setStreamName('depth')
    st.depth.link(xd.input)
    with dai.Device(p) as dev:
        say(f'USB link speed while streaming: {dev.getUsbSpeed().name}')
        qr = dev.getOutputQueue('rgb', 4, False)
        qd = dev.getOutputQueue('depth', 4, False)
        return _collect(qr.tryGet, qd.tryGet, secs)


def depth_stats(depth_mm):
    """numpy uint16 millimetres -> dict (pure, unit-tested)."""
    import numpy as np
    d = depth_mm.astype('float32') / 1000.0
    valid = d[d > 0]
    h, w = d.shape
    centre = d[h // 2 - 10:h // 2 + 10, w // 2 - 10:w // 2 + 10]
    centre = centre[centre > 0]
    out = {'shape': (w, h), 'valid_frac': valid.size / d.size}
    if valid.size:
        out.update(p05=float(np.percentile(valid, 5)), p50=float(np.percentile(valid, 50)),
                   p95=float(np.percentile(valid, 95)),
                   centre=float(np.median(centre)) if centre.size else float('nan'),
                   bands=[float(((valid >= a) & (valid < b)).sum() / d.size)
                          for a, b in ((0, 2), (2, 5), (5, 10), (10, 1e9))])
    return out


def oak_stream(dai, secs):
    say()
    say(f'-- live test: colour 640x480 + stereo depth, {secs} s --')
    v3 = not hasattr(dai.node, 'XLinkOut')
    say(f'using depthai {"v3" if v3 else "v2"} style pipeline')
    rgb, depth, fps_rgb, fps_depth = (_stream_v3 if v3 else _stream_v2)(dai, secs)
    say(f'colour frames: {fps_rgb:.1f} per second'
        + (f' ({rgb.getWidth()}x{rgb.getHeight()})' if rgb is not None else ' (none received)'))
    say(f'depth frames:  {fps_depth:.1f} per second')
    if depth is None:
        return
    try:
        frame = depth.getFrame()
        s = depth_stats(frame)
        say(f'depth image: {s["shape"][0]}x{s["shape"][1]}, '
            f'{100 * s["valid_frac"]:.0f}% of pixels have a distance')
        if 'p50' in s:
            say(f'distances in view: 5% {s["p05"]:.2f} m, median {s["p50"]:.2f} m, 95% {s["p95"]:.2f} m')
            say(f'distance at image centre: {s["centre"]:.2f} m  (check with a tape measure)')
            b = s['bands']
            say(f'pixels by distance: <2 m {100 * b[0]:.0f}%, 2-5 m {100 * b[1]:.0f}%, '
                f'5-10 m {100 * b[2]:.0f}%, >10 m {100 * b[3]:.0f}%')
    except Exception as e:  # noqa: BLE001
        say(f'depth statistics: [failed: {type(e).__name__}: {e}]')
        return
    try:
        import cv2
        import numpy as np
        if rgb is not None:
            cv2.imwrite('oak_rgb.jpg', rgb.getCvFrame())
        vis = (np.clip(frame.astype('float32') / 8000.0, 0, 1) * 255).astype('uint8')
        vis = cv2.applyColorMap(255 - vis, cv2.COLORMAP_JET)
        vis[frame == 0] = 0
        cv2.imwrite('oak_depth.png', vis)
        say('saved oak_rgb.jpg and oak_depth.png (red = near, blue = 8 m+, black = no data)')
    except Exception as e:  # noqa: BLE001
        say(f'(snapshots not saved: {type(e).__name__}: {e})')


def oak_report(secs):
    section('3. OAK-D LITE')
    try:
        import depthai as dai
    except ImportError:
        say('The depthai Python library is not installed here.')
        say('Run this script where it is (e.g. on the Pi in (env)) with:')
        say('    python3 sensor_diag.py --skip-lidar --skip-ros')
        return
    try:
        if not oak_info(dai):
            return
    except Exception as e:  # noqa: BLE001
        say(f'device info failed: {type(e).__name__}: {e}')
        return
    time.sleep(3)  # let the camera reboot before streaming
    try:
        oak_stream(dai, secs)
    except Exception as e:  # noqa: BLE001
        say(f'live test failed: {type(e).__name__}: {e}')
        say('-> Send me this error; the camera info above is still valid.')


# --------------------------------------------------------------------------
# ROS inventory: what is already installed that we can build on
# --------------------------------------------------------------------------

GROUPS = [
    ('OAK camera drivers', ('depthai', 'oak')),
    ('LiDAR drivers', ('ldlidar', 'ld06', 'ld19', 'lidar', 'rplidar', 'sllidar')),
    ('Localisation', ('robot_localization', 'nmea', 'ublox', 'imu')),
    ('Mapping / SLAM', ('rtabmap', 'slam_toolbox', 'cartographer', 'octomap')),
    ('Scan / cloud tools', ('laserscan', 'laser_filters', 'pointcloud', 'pcl', 'depth_image_proc',
                            'laser_geometry')),
    ('Vision', ('cv_bridge', 'image_transport', 'vision_msgs', 'image_proc')),
    ('Viewers', ('rviz', 'foxglove', 'rosboard', 'rosbag2_storage_mcap')),
]


def ros_report():
    section('4. ROS: what is installed and what the class stack can launch')
    if not shutil.which('ros2'):
        say('ros2 is not on the PATH in this shell (run source_ros2 first, or this is not the container).')
        return
    say(f'ROS distro: {os.environ.get("ROS_DISTRO", "?")}')
    pkgs = run('ros2 pkg list', 40).splitlines()
    say(f'{len(pkgs)} packages installed')
    for title, keys in GROUPS:
        hits = sorted(p for p in pkgs if any(k in p for k in keys))
        say(f'{title}: {", ".join(hits) if hits else "none"}')
    nav2 = [p for p in pkgs if p.startswith('nav2')]
    say(f'Nav2: {len(nav2)} packages'
        + (f' (bringup: {"nav2_bringup" in nav2}, mppi: {"nav2_mppi_controller" in nav2}, '
           f'smac: {"nav2_smac_planner" in nav2}, costmap: {"nav2_costmap_2d" in nav2})' if nav2 else ''))
    say()
    say('sensor launch files:')
    say(run("find /home/projects -maxdepth 9 -iname '*.launch.py' 2>/dev/null | "
            "grep -i -E 'oak|depthai|ld06|ld19|lidar|laser|camera|sensor|all_' | head -40") or 'none found')
    cfg = '/home/projects/ros2_ws/src/ucsd_robocar_hub2/ucsd_robocar_nav2_pkg/config/car_config.yaml'
    if os.path.exists(cfg):
        say()
        say('car_config.yaml (which sensors the class launch starts):')
        say(open(cfg).read().strip())
    say()
    say('topics live right now:')
    say(run('ros2 topic list -t', 15) or 'none')


# --------------------------------------------------------------------------

def selftest():
    def packet(speed, start, end, dists):
        b = bytearray([0x54, 0x2C, speed & 0xFF, speed >> 8,
                       int(start * 100) & 0xFF, int(start * 100) >> 8])
        for d in dists:
            b += bytes([d & 0xFF, d >> 8, 200])
        b += bytes([int(end * 100) & 0xFF, int(end * 100) >> 8, 0, 0])
        b.append(crc8(b))
        return bytes(b)

    assert CRC_TABLE[:8] == [0x00, 0x4D, 0x9A, 0xD7, 0x79, 0x34, 0xE3, 0xAE]
    stream, n_pk = bytearray(b'\x54\x00junk'), 0
    for rev in range(3):
        a = 0.0
        while a < 360.0 - 1e-6:
            end = (a + 11 * 0.8) % 360.0
            dists = [0 if (int(a) // 9) % 5 == 0 else 1500 + int(a * 10)] * 12
            if a < 9.6:
                dists = [300] * 12            # a box 0.3 m away near 0 deg
            stream += packet(3600, a, end, dists)
            n_pk += 1
            a += 9.6
    corrupt = bytearray(packet(3600, 10, 18.8, [1000] * 12))
    corrupt[20] ^= 0xFF
    stream += corrupt
    pk, bad = parse_ld06(bytes(stream))
    assert len(pk) == n_pk and bad == 1, (len(pk), n_pk, bad)
    s = summarise_ld06(pk)
    assert abs(s['rot_hz'] - 10.0) < 1e-6
    assert abs(s['pts_per_rev'] - 450) < 1, s['pts_per_rev']
    assert abs(s['sample_rate'] - 4500) < 10
    assert abs(s['range_min'] - 0.3) < 1e-6
    assert s['sectors'][0][2] == 0.3 and 0 < s['valid_frac'] < 1
    try:
        import numpy as np
        d = np.zeros((480, 640), dtype='uint16')
        d[:, :320] = 1000
        d[:, 320:480] = 4000
        st = depth_stats(d)
        assert abs(st['valid_frac'] - 0.75) < 1e-6 and abs(st['bands'][0] - 0.5) < 1e-6
        assert abs(st['bands'][1] - 0.25) < 1e-6 and st['shape'] == (640, 480)
        print('depth statistics: OK')
    except ImportError:
        print('numpy not installed here - depth statistics test skipped')
    print(f'LiDAR parser: OK ({len(pk)} packets, 1 corrupted packet rejected)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lidar-port', default='/dev/lidar')
    ap.add_argument('--secs', type=float, default=4.0)
    ap.add_argument('--skip-lidar', action='store_true')
    ap.add_argument('--skip-oak', action='store_true')
    ap.add_argument('--skip-ros', action='store_true')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    say(f'sensor_diag report - {time.strftime("%Y-%m-%d %H:%M:%S")}')
    system_report()
    if not a.skip_lidar:
        lidar_report(a.lidar_port, a.secs)
    if not a.skip_oak:
        oak_report(a.secs)
    if not a.skip_ros:
        ros_report()
    try:
        with open('sensor_report.txt', 'w') as f:
            f.write('\n'.join(OUT) + '\n')
        print('\nSaved: sensor_report.txt')
    except Exception as e:  # noqa: BLE001
        print(f'\n(could not save sensor_report.txt: {e})')


if __name__ == '__main__':
    main()
