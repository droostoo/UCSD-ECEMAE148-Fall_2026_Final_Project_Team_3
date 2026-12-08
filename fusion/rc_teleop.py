#!/usr/bin/env python3
"""
rc_teleop.py - drive the car through ROS with the TX15.

    TX15 -> RP4TD-M receiver -> Arduino (ELRSController firmware, a USB game controller)
         -> /dev/input/js0 -> this node -> /teleop -> ackermann_mux -> VESC

/teleop has the highest priority in the class motor stack (100, above /drive at 10),
so the radio always wins over autonomy, and the wheel odometry sees every steering
command, which mapping needs.

Controls (from the Arduino as the Pi sees it):
    axis 0      steering
    axis 3      throttle
    button 11   KILL: on when SA is in KILL or the middle, or when the radio link is
                lost (the Arduino's failsafe). Off = run.

Safety rules:
  - Killed, joystick missing, or joystick unreadable -> publish STOP on /teleop 20 times
    a second. Publishing (rather than going silent) keeps /teleop in control, so nothing
    on /drive can move the car while you have it killed.
  - After a kill, or when the node starts, the throttle must sit centred for
    rearm_hold_s before the sticks do anything (the Arduino does this as well).
  - Speed and steering are capped by max_speed, max_reverse and max_steer.
  - The stick is read the moment the Arduino sends a change (no polling delay) and
    published straight away, at most max_rate_hz times a second.
  - If this node itself stops, /teleop goes quiet; the mux drops it after 0.2 s.
  - yield_to_autonomy (v69, off unless godspeed_drive drive:=true): until v68 this node sent STOP 20 times a
    second even with the sticks centred, and /teleop outranks /drive, so the navigator could never move the
    car (8 Dec). With it on, ARMED + throttle centred sends one STOP and then nothing; the navigator's
    commands pass. Throttle, kill, lost link: sent as always, and the navigator drops its route when it
    sees any state but ARMED on /rc/state, and stops if /rc/state goes quiet.

STOP is a speed of stop_speed m/s, not 0. The class speed conversion is
erpm = 4179.23 * speed + 256.33, so 0 m/s would ask the motor for 256 ERPM.
-256.33 / 4179.23 = -0.0613 m/s asks for exactly 0 ERPM. No calibration is changed.

Check mode - no ROS, nothing published, safe with everything running or not:
    python3 rc_teleop.py --check
prints what the node WOULD send. Use it to confirm forward is forward and left is left.

Normal use (from godspeed.launch.py teleop:=true, which reads config/fusion.yaml):
    python3 rc_teleop.py --ros-args -r __node:=rc_teleop --params-file config/fusion.yaml
"""
import errno
import os
import select
import struct
import sys
import time

DEFAULTS = {
    'device': '/dev/input/js0',
    'steer_axis': 0,
    'throttle_axis': 3,
    'kill_button': 11,
    'steer_sign': -1.0,      # flip if stick LEFT shows RIGHT in --check
    'throttle_sign': -1.0,   # flip if stick FORWARD shows BACKWARD in --check
    'deadband': 0.05,        # fraction of full stick treated as centred
    'max_speed': 4.11,       # m/s forward at full stick (75% of the VESC's 23250 ERPM limit)
    'max_reverse': 4.11,     # m/s backward at full stick
    'max_steer': 0.415,      # rad (23.8 deg): just inside the VESC servo limits 0.05-0.95 with centre 0.5112
    'stop_speed': -0.0613,   # m/s that the class conversion turns into 0 ERPM
    'rearm_hold_s': 0.5,     # throttle must be centred this long before driving
    'rate_hz': 20.0,         # re-send rate when nothing changes (mux drops /teleop after 0.2 s)
    'max_rate_hz': 100.0,    # most commands per second while the sticks are moving
    'topic': '/teleop',
    # Startup countdown (godspeed.launch.py turns hold_until_ready on unless countdown:=false):
    # the car is held stopped until startup_guard says READY on ready_topic, or
    # ready_timeout_s has passed without it (then driving is allowed and a warning logged).
    'hold_until_ready': False,
    'ready_topic': '/startup/ready',
    'ready_timeout_s': 90.0,
    # v69, for the navigator (godspeed_drive.launch.py drive:=true turns it on): while ARMED with the throttle
    # centred, say NOTHING on /teleop, so that the mux lets /drive through 0.2 s later. Any throttle, the kill
    # switch, a lost radio link or a missing joystick publish as before and take the car back at once.
    'yield_to_autonomy': False,
    'state_topic': '/rc/state',     # the state as text, 20 times a second: the navigator stops without it
}

JS_EVENT_BUTTON, JS_EVENT_AXIS, JS_EVENT_INIT = 0x01, 0x02, 0x80
EVENT = struct.Struct('IhBB')   # time (ms), value, type, number


def shape(raw, deadband):
    """Raw joystick value (-32767..32767) -> -1..1 with a centre deadband.
    Returns 0.0 inside the deadband and rescales the rest so it starts from 0."""
    x = max(-1.0, min(1.0, raw / 32767.0))
    if abs(x) <= deadband:
        return 0.0
    return (abs(x) - deadband) / (1.0 - deadband) * (1.0 if x > 0 else -1.0)


class Joystick:
    """Non-blocking reader for a Linux joystick device. Reopens it if it goes away."""

    def __init__(self, path):
        self.path = path
        self.fd = None
        self.axes, self.buttons = {}, {}
        self.error = 'not opened yet'
        self.next_try = 0.0

    def poll(self, now):
        """Read every waiting event. Returns True while the device is readable."""
        if self.fd is None:
            if now < self.next_try:
                return False
            try:
                self.fd = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK)
                self.axes, self.buttons = {}, {}   # the kernel resends the full state
                self.error = None
            except OSError as e:
                self.error = f'{self.path}: {e.strerror}'
                self.next_try = now + 1.0
                return False
        try:
            while True:
                data = os.read(self.fd, EVENT.size * 64)
                if not data:
                    raise OSError(errno.ENODEV, 'device closed')
                for i in range(0, len(data) - EVENT.size + 1, EVENT.size):
                    _, value, kind, number = EVENT.unpack_from(data, i)
                    kind &= ~JS_EVENT_INIT
                    if kind == JS_EVENT_AXIS:
                        self.axes[number] = value
                    elif kind == JS_EVENT_BUTTON:
                        self.buttons[number] = value
        except BlockingIOError:
            return True                            # all events read
        except OSError as e:
            self.error = f'{self.path}: {e.strerror or e}'
            self.close()
            self.next_try = now + 1.0
            return False

    def close(self):
        if self.fd is not None:
            try:
                os.close(self.fd)
            except OSError:
                pass
        self.fd = None


class TeleopLogic:
    """Turns joystick state into (state, speed m/s, steering rad). No ROS in here."""

    def __init__(self, p):
        self.p = p
        self.needs_rearm = True
        self.centred_since = None
        self.ready = False              # set by the ROS node when the startup countdown says READY
        self.ready_deadline = None
        self.hold_expired = False

    def stop(self, state):
        self.needs_rearm = True
        self.centred_since = None
        return state, self.p['stop_speed'], 0.0

    def step(self, ok, axes, buttons, now):
        p = self.p
        if not ok:
            return self.stop('NO JOYSTICK')
        if p.get('hold_until_ready') and not self.ready and not self.hold_expired:
            if self.ready_deadline is None:
                self.ready_deadline = now + p['ready_timeout_s']
            if now < self.ready_deadline:
                return self.stop('STARTING')       # countdown running: hands off
            self.hold_expired = True
        kill = buttons.get(p['kill_button'])
        if kill is None:
            return self.stop('KILL UNKNOWN')       # never seen the kill button: stay stopped
        if kill:
            return self.stop('KILLED')
        thr_raw = axes.get(p['throttle_axis'])
        steer_raw = axes.get(p['steer_axis'])
        if thr_raw is None or steer_raw is None:
            return self.stop('NO AXES')
        thr = p['throttle_sign'] * shape(thr_raw, p['deadband'])
        steer = p['steer_sign'] * shape(steer_raw, p['deadband'])
        angle = steer * p['max_steer']
        if self.needs_rearm:
            if thr != 0.0:
                self.centred_since = None
                return 'CENTRE THROTTLE', p['stop_speed'], 0.0
            if self.centred_since is None:
                self.centred_since = now
            if now - self.centred_since < p['rearm_hold_s']:
                return 'ARMING', p['stop_speed'], 0.0
            self.needs_rearm = False
        if thr == 0.0:
            return 'ARMED', p['stop_speed'], angle
        # Start both directions from stop_speed (0 ERPM), so a small backward stick
        # can never come out as a small FORWARD motor command because of the offset.
        if thr > 0:
            speed = p['stop_speed'] + thr * (p['max_speed'] - p['stop_speed'])
        else:
            speed = p['stop_speed'] + thr * (p['max_reverse'] + p['stop_speed'])
        return 'DRIVING', speed, angle


def describe(state, speed, angle, p):
    if abs(speed - p['stop_speed']) < 1e-6:
        move = 'STOP           '
    else:
        move = f'{speed:+.2f} m/s {"FORWARD " if speed > 0 else "BACKWARD"}'
    turn = 'straight' if angle == 0 else f'{angle:+.3f} rad {"LEFT" if angle > 0 else "RIGHT"}'
    return f'{state:15s} {move}  steering {turn}'


def check_mode(p, seconds=None):
    """Print what the node would publish. No ROS, nothing sent anywhere."""
    js, logic = Joystick(p['device']), TeleopLogic(p)
    print(f'CHECK MODE - nothing is sent to the car. Reading {p["device"]}. Ctrl-C to stop.')
    print('Flip SA to RUN, centre the throttle, then push FORWARD and steer LEFT.\n')
    end = None if seconds is None else time.time() + seconds
    try:
        while end is None or time.time() < end:
            now = time.time()
            ok = js.poll(now)
            state, speed, angle = logic.step(ok, js.axes, js.buttons, now)
            extra = '' if ok else f'  ({js.error})'
            raw = (f'  raw a{p["steer_axis"]}={js.axes.get(p["steer_axis"], "?")} '
                   f'a{p["throttle_axis"]}={js.axes.get(p["throttle_axis"], "?")} '
                   f'b{p["kill_button"]}={js.buttons.get(p["kill_button"], "?")}')
            print('\r' + describe(state, speed, angle, p) + raw + extra + '      ',
                  end='', flush=True)
            select.select([], [], [], 1.0 / p['rate_hz'])
    except KeyboardInterrupt:
        pass
    js.close()
    print()


def drive_loop(js, logic, p, publish, log, stop, tell=None):
    """Wait for the Arduino's events and publish as soon as anything changes.

    select() sleeps until the joystick has new data, so a stick movement is read the
    moment the Arduino sends it (no polling delay). Rules for publishing:
      - kill / stop states: published immediately, every time they change
      - stick changes: published immediately, but at most max_rate_hz per second
      - nothing changed: re-sent every 1/rate_hz s so the mux keeps /teleop active
    publish(speed, angle) sends one command; log(state, ok, error) reports changes.
    stop is a threading.Event that ends the loop."""
    heartbeat = 1.0 / p['rate_hz']
    min_gap = 1.0 / p['max_rate_hz']
    last_pub, last_cmd, last_state, pending = -1e9, None, None, False
    sent_state = None                                  # the state of the last command really sent on /teleop
    while not stop.is_set():
        now = time.monotonic()
        wait = heartbeat - (now - last_pub)
        if pending:
            wait = min(wait, min_gap - (now - last_pub))
        fds = [js.fd] if js.fd is not None else []
        if not fds:
            wait = min(wait, 0.1)              # joystick missing: keep retrying to open it
        if wait > 0:
            select.select(fds, [], [], wait)
        ok = js.poll(time.time())
        state, speed, angle = logic.step(ok, js.axes, js.buttons, time.time())
        cmd = (round(speed, 4), round(angle, 4))
        if state != last_state:
            log(state, last_state, ok, js.error)
        stopping = state not in ('ARMED', 'DRIVING')
        if cmd != last_cmd or state != last_state:
            pending = True
        now = time.monotonic()
        since = now - last_pub
        if since >= heartbeat or (pending and (since >= min_gap or
                                               (stopping and state != last_state))):
            # yielding: once ONE stop has gone out in ARMED, stay silent so /drive gets through
            if not (p.get('yield_to_autonomy') and state == 'ARMED' and sent_state == 'ARMED'):
                publish(speed, angle)
                sent_state = state
            if tell is not None:
                tell(state)
            last_pub, last_cmd, pending = now, cmd, False
        last_state = state


def ros_main():
    import threading

    import rclpy
    from rclpy.node import Node
    from ackermann_msgs.msg import AckermannDriveStamped

    class RcTeleop(Node):
        def __init__(self):
            super().__init__('rc_teleop')
            self.p = {k: self.declare_parameter(k, v).value for k, v in DEFAULTS.items()}
            self.js = Joystick(self.p['device'])
            self.logic = TeleopLogic(self.p)
            self.pub = self.create_publisher(AckermannDriveStamped, self.p['topic'], 1)
            self.stop = threading.Event()
            from std_msgs.msg import String
            self.String = String
            self.state_pub = self.create_publisher(String, self.p['state_topic'], 5)
            if self.p['yield_to_autonomy']:
                self.get_logger().warning('YIELDING TO THE NAVIGATOR: with the throttle centred and SA on RUN, commands on '
                                          '/drive move the car. Throttle or KILL takes it back.')
            self.get_logger().info(
                f'reading {self.p["device"]} -> {self.p["topic"]}: steering axis '
                f'{self.p["steer_axis"]}, throttle axis {self.p["throttle_axis"]}, kill button '
                f'{self.p["kill_button"]}; max {self.p["max_speed"]} m/s forward, '
                f'{self.p["max_reverse"]} m/s back, {self.p["max_steer"]} rad steering; '
                f'publishes on every stick change (up to {self.p["max_rate_hz"]:.0f}/s)')
            if self.p['hold_until_ready']:
                from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
                from std_msgs.msg import Bool
                latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                     durability=DurabilityPolicy.TRANSIENT_LOCAL)
                self.create_subscription(Bool, self.p['ready_topic'], self.on_ready, latched)
                self.create_timer(1.0, self.check_hold)
                self.told_expired = False
                self.get_logger().info('Holding the car stopped until the startup countdown says READY.')
            self.thread = threading.Thread(
                target=drive_loop, daemon=True,
                args=(self.js, self.logic, self.p, self.send, self.report, self.stop, self.tell))
            self.thread.start()

        def on_ready(self, msg):
            if msg.data and not self.logic.ready:
                self.logic.ready = True
                self.get_logger().info('Startup countdown READY: sticks work once the throttle has been centred.')

        def check_hold(self):
            if self.logic.hold_expired and not self.told_expired:
                self.told_expired = True
                self.get_logger().warning(
                    f'No READY from the startup countdown in {self.p["ready_timeout_s"]:.0f} s: '
                    'driving allowed anyway. Is startup_guard running?')

        def send(self, speed, angle):
            out = AckermannDriveStamped()
            out.header.stamp = self.get_clock().now().to_msg()
            out.header.frame_id = 'base_link'
            out.drive.speed = float(speed)
            out.drive.steering_angle = float(angle)
            self.pub.publish(out)

        def tell(self, state):
            self.state_pub.publish(self.String(data=state))

        def report(self, state, previous, ok, error):
            if {state, previous} == {'ARMED', 'DRIVING'}:
                return                                  # normal driving, don't spam the log
            msg = 'RC ' + state + ('' if ok else f' ({error})')
            if state in ('ARMED', 'DRIVING'):
                self.get_logger().info(msg)
            else:
                self.get_logger().warning(msg + ' - car held stopped')

    rclpy.init()
    node = RcTeleop()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop.set()
        node.thread.join(timeout=1.0)
        node.js.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    if '--check' in sys.argv:
        params = dict(DEFAULTS)
        for arg in sys.argv[1:]:                    # e.g. steer_sign:=1 for a quick test
            if ':=' in arg:
                k, v = arg.split(':=', 1)
                params[k] = type(DEFAULTS[k])(v)
        check_mode(params)
    else:
        ros_main()
