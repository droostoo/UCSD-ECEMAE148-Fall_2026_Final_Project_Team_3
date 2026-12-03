import glob, math, os, select, sys, time
PORT, BAUD, LISTEN = os.environ.get('GPS_PORT', '/dev/gps'), 115200, float(os.environ.get('GPS_SECS', '12'))

def nmea_deg(v, hemi):
    if not v: return None
    d = float(v); deg = int(d // 100); out = deg + (d - 100 * deg) / 60.0
    return -out if hemi in ('S', 'W') else out

def parse_nmea(lines):
    """-> summary dict from raw NMEA lines."""
    s = {'types': {}, 'gga': None, 'rmc': None, 'fixes': []}
    for ln in lines:
        ln = ln.strip()
        if not ln.startswith('$') or len(ln) < 7: continue
        f = ln.split('*')[0].split(',')
        kind = f[0][3:] if not f[0].startswith('$P') else f[0][1:]
        s['types'][kind] = s['types'].get(kind, 0) + 1
        try:
            if kind == 'GGA' and len(f) > 9:
                s['gga'] = {'quality': int(f[6] or 0), 'sats': int(f[7] or 0), 'hdop': float(f[8] or 99),
                            'lat': nmea_deg(f[2], f[3]), 'lon': nmea_deg(f[4], f[5])}
                if s['gga']['quality'] > 0 and s['gga']['lat'] is not None:
                    s['fixes'].append((s['gga']['lat'], s['gga']['lon']))
            elif kind == 'RMC' and len(f) > 8:
                s['rmc'] = {'valid': f[2] == 'A', 'speed_ms': float(f[7] or 0) * 0.5144, 'course': f[8] or '-'}
        except ValueError:
            pass
    return s

def spread_m(fixes):
    """Largest distance of any fix from the average position, in metres."""
    if len(fixes) < 2: return 0.0
    la = sum(p[0] for p in fixes) / len(fixes); lo = sum(p[1] for p in fixes) / len(fixes)
    k = 111320.0
    return max(math.hypot((p[0] - la) * k, (p[1] - lo) * k * math.cos(math.radians(la))) for p in fixes)

def holders(port):
    """Programs (in this container) that have the GPS port open."""
    try: real = os.path.realpath(port)
    except OSError: return []
    out = []
    for fd in glob.glob('/proc/[0-9]*/fd/*'):
        try:
            if os.path.realpath(fd) == real:
                pid = fd.split('/')[2]
                if int(pid) != os.getpid():
                    out.append(pid + ' ' + open(f'/proc/{pid}/cmdline').read().replace('\0', ' ')[:70])
        except OSError: pass
    return sorted(set(out))

def read_serial(port, secs):
    import termios
    fd = os.open(port, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        a = termios.tcgetattr(fd)
        a[0] = a[1] = a[3] = 0; a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        a[4] = a[5] = termios.B115200
        termios.tcsetattr(fd, termios.TCSANOW, a)
    except Exception: pass
    buf, end = b'', time.time() + secs
    while time.time() < end:
        if select.select([fd], [], [], 0.2)[0]:
            try: buf += os.read(fd, 4096)
            except OSError: break
    os.close(fd)
    return buf.decode('ascii', errors='replace').splitlines()

def ros_listen(secs):
    """-> (nodes, {topic: info}) for every GPS-like topic that exists."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import NavSatFix
    from geometry_msgs.msg import TwistStamped
    rclpy.init(); node = Node('gps_probe')
    end = time.time() + 2.5
    while time.time() < end: rclpy.spin_once(node, timeout_sec=0.1)
    found = {}
    def watch(topic, typ, cls):
        pubs = sorted({p.node_name for p in node.get_publishers_info_by_topic(topic)})
        info = found[topic] = {'type': typ, 'pubs': pubs, 'n': 0, 'fixes': [], 'last': None}
        def cb(m, info=info):
            info['n'] += 1; info['last'] = m
            if typ.endswith('NavSatFix') and m.status.status >= 0: info['fixes'].append((m.latitude, m.longitude))
        node.create_subscription(cls, topic, cb, qos_profile_sensor_data)
    for topic, types in node.get_topic_names_and_types():
        if 'sensor_msgs/msg/NavSatFix' in types: watch(topic, 'sensor_msgs/msg/NavSatFix', NavSatFix)
        elif 'geometry_msgs/msg/TwistStamped' in types and 'vel' in topic: watch(topic, 'geometry_msgs/msg/TwistStamped', TwistStamped)
        elif any(k in topic.lower() for k in ('gps', 'nmea', 'navsat', 'gnss')): found[topic] = {'type': ', '.join(types), 'pubs': sorted({p.node_name for p in node.get_publishers_info_by_topic(topic)}), 'n': None}
    nodes = sorted(n for n in node.get_node_names() if any(k in n.lower() for k in ('gps', 'nmea', 'navsat', 'gnss', 'fusion', 'ublox')))
    end = time.time() + secs
    while time.time() < end and any(i['n'] is not None for i in found.values()): rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node(); rclpy.shutdown()
    return nodes, found

def main():
    print('=== GPS PROBE ===')
    print('port:', PORT, '->', os.path.realpath(PORT) if os.path.exists(PORT) else 'MISSING',
          '| other serial ports:', ' '.join(sorted(glob.glob('/dev/ttyUSB*') + glob.glob('/dev/ttyACM*'))) or 'none')
    held = holders(PORT) if os.path.exists(PORT) else []
    print('programs holding the port:', '; '.join(held) or 'none')
    try:
        from ament_index_python.packages import get_package_prefix
        get_package_prefix('nmea_navsat_driver'); driver = True
    except Exception: driver = False
    print('nmea_navsat_driver installed:', 'yes' if driver else 'NO')
    nodes, topics = ros_listen(LISTEN)
    print('GPS-like nodes running:', ', '.join(nodes) or 'none')
    live_fix = None
    for t, i in sorted(topics.items()):
        if i['n'] is None: print(f'topic {t} [{i["type"]}] from {i["pubs"] or "nobody"}'); continue
        line = f'topic {t} [{i["type"].split("/")[-1]}] from {i["pubs"] or "nobody"}: {i["n"]} msgs ({i["n"] / LISTEN:.1f}/s)'
        m = i['last']
        if m is not None and i['type'].endswith('NavSatFix'):
            c = m.position_covariance
            line += (f' | status {m.status.status} (-1 = no fix) | lat {m.latitude:.6f} lon {m.longitude:.6f} | frame "{m.header.frame_id}"'
                     f' | claimed accuracy {math.sqrt(max(c[0], 0)):.1f} m | wander while still {spread_m(i["fixes"]):.2f} m')
            if i['fixes']: live_fix = t
        elif m is not None:
            line += f' | speed {math.hypot(m.twist.linear.x, m.twist.linear.y):.2f} m/s'
        print(line)
    raw = None
    # GPS sources already in ROS: position/velocity topics that some node other than the fusion publishes
    active = {t: i for t, i in topics.items() if i['n'] is not None and i['pubs'] and i['pubs'] != ['navsat_transform']}
    if not active and not held and os.path.exists(PORT):
        try:
            raw = parse_nmea(read_serial(PORT, 6.0))
            print('raw port, 6 s:', ' '.join(f'{k}x{v}' for k, v in sorted(raw['types'].items())) or 'NOTHING RECEIVED')
            if raw['gga']: print('  GGA:', raw['gga'], '| wander', f'{spread_m(raw["fixes"]):.2f} m', '(quality 0 = no fix, 1 = GPS, 2 = DGPS, 4/5 = RTK)')
            if raw['rmc']: print('  RMC:', raw['rmc'])
        except Exception as e:
            print('raw port could not be read:', e)
    base = 'ros2 launch /home/projects/final_project/fusion/godspeed.launch.py teleop:=true global_ekf:=true'
    print('\nVERDICT:')
    if live_fix not in active: live_fix = None
    if live_fix == '/fix' and '/vel' in active and active['/vel']['n']:
        print('  A GPS node is already publishing /fix and /vel with a fix. Use it:\n  ' + base + ' gps:=false')
    elif live_fix or any(i['n'] for i in active.values()):
        print('  A GPS node is already running, but not on the names the fusion expects (/fix and /vel).\n  Do NOT launch with gps:=true. Paste this output.')
    elif active or held:
        print('  Something is using the GPS but no position is coming out. Paste this output.')
    elif raw and raw['gga'] and raw['gga']['quality'] > 0 and driver:
        print('  Port is free and the GPS has a fix. Start the fusion\'s own GPS driver:\n  ' + base + ' gps:=true')
    elif raw and raw['gga'] and raw['gga']['quality'] > 0:
        print('  GPS has a fix but nmea_navsat_driver is not installed. Paste this output.')
    elif raw and raw['types']:
        print('  GPS is talking but has NO FIX yet. Wait a minute or two under open sky and run this again.')
    else:
        print('  No GPS data found. Check the GPS cable, then paste this output.')

if __name__ == '__main__':
    main()
