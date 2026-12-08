#!/usr/bin/env python3
"""
startup_guard.py - the countdown after launching: hands off the car until everything is up.

Started by godspeed.launch.py (countdown:=false leaves it out). It waits for each part
that this launch started, shows a countdown, and then says READY:

    in the launch terminal    >>>>> HANDS OFF THE CAR  12 s   waiting for: gyro zero, camera
                              >>>>> READY: you can touch and drive the car. Took 9.4 s (...)
    in Foxglove (3D panel)    /startup/marker: red "HANDS OFF 12" above the car, then a
                              green "READY" for 5 s. Tick the topic once in the 3D panel.
    for other programs        /startup/ready (True when ready; kept for late listeners)
                              /startup/status (one line of text, once a second)

What it waits for (only the parts this launch started):
    motors        first wheel odometry (/odom)
    filter 1      first output of the local filter (/odometry/local)
    LiDAR         first scan (/scan)
    gyro zero     the IMU reader has zeroed the gyro (/imu/zeroed). This is the part that
                  needs the car STILL: about 2 s without anything touching it
    localizer 2   first map from slam_toolbox (/map)
    camera        first depth frame information (/oak/stereo/camera_info)

READY comes when everything has arrived and at least min_s has passed, or at max_s
whatever is missing (then it says what never came). The number shown counts down from
countdown_s; if everything is up sooner it finishes early, and if something is late it
keeps saying what it is still waiting for. The summary line says how long each part took,
so countdown_s can be set from real starts. Settings: startup_guard in config/fusion.yaml.

While the countdown runs, rc_teleop holds the car stopped (TX15 sticks do nothing).
"""
import math

CHECKS = [            # key, label, topic
    ('motors', 'motors', '/odom'),
    ('filter1', 'filter 1', '/odometry/local'),
    ('lidar', 'LiDAR', '/scan'),
    ('imu', 'gyro zero', '/imu/zeroed'),
    ('localizer2', 'localizer 2', '/map'),
    ('camera', 'camera', '/oak/stereo/camera_info'),
]


class Countdown:
    """No ROS in here. Times are seconds since the launch started."""

    def __init__(self, waiting_for, countdown_s=15.0, min_s=5.0, max_s=60.0):
        self.labels = {k: label for k, label, _ in CHECKS if k in waiting_for}
        self.countdown_s, self.min_s, self.max_s = countdown_s, min_s, max_s
        self.arrived = {}
        self.ready_at = None

    def mark(self, key, t):
        if key in self.labels and key not in self.arrived:
            self.arrived[key] = t

    def missing(self):
        return [label for k, label in self.labels.items() if k not in self.arrived]

    def update(self, t):
        """-> ('WAIT', seconds to show or None, still missing) or ('READY', None, never arrived)."""
        missing = self.missing()
        if self.ready_at is None and ((not missing and t >= self.min_s) or t >= self.max_s):
            self.ready_at = t
        if self.ready_at is not None:
            return 'READY', None, missing
        left = math.ceil(self.countdown_s - t)
        return 'WAIT', (left if left > 0 else None), missing

    def line(self, t):
        state, left, missing = self.update(t)
        if state == 'READY':
            took = ', '.join(f'{self.labels[k]} {s:.1f} s' for k, s in
                             sorted(self.arrived.items(), key=lambda kv: kv[1]))
            text = f'READY: you can touch and drive the car. Took {self.ready_at:.1f} s ({took or "nothing waited for"})'
            if missing:
                text += f'. NEVER STARTED: {", ".join(missing)}'
            return text
        what = ', '.join(missing) if missing else 'nothing (finishing)'
        if left is not None:
            return f'HANDS OFF THE CAR  {left:2d} s   waiting for: {what}'
        return (f'HANDS OFF THE CAR  still waiting for: {what} '
                f'(giving up in {math.ceil(self.max_s - t)} s)')

    def hint(self, t):
        """A one-off hint when only the gyro is holding things up."""
        if self.missing() == ['gyro zero'] and t > 10.0:
            return ('Only the gyro zero is missing: it needs the car completely still for 2 s. '
                    'Is something touching or shaking it?')
        return None


def main():
    import time

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from std_msgs.msg import Bool, String

    try:
        from visualization_msgs.msg import Marker
    except ImportError:            # no marker in Foxglove then; the terminal countdown still works
        Marker = None

    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
    any_publisher = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                               durability=DurabilityPolicy.VOLATILE)

    LOCALIZER2_TOPIC = ['/map']

    def message_type(key):
        if key == 'imu':
            return Bool
        if key in ('motors', 'filter1'):
            from nav_msgs.msg import Odometry
            return Odometry
        if key == 'lidar':
            from sensor_msgs.msg import LaserScan
            return LaserScan
        if key == 'localizer2':
            from nav_msgs.msg import Odometry, OccupancyGrid
            return Odometry if LOCALIZER2_TOPIC[0].startswith('/odometry') else OccupancyGrid
        from sensor_msgs.msg import CameraInfo
        return CameraInfo

    class StartupGuard(Node):
        def __init__(self):
            super().__init__('startup_guard')
            p = self.declare_parameter
            wants = {k: bool(p(f'wait_{k}', False).value) for k, _, _ in CHECKS if k != 'filter1'}
            wants['filter1'] = wants['motors'] or wants['imu']     # filter 1 needs one of the two
            self.cd = Countdown({k for k, on in wants.items() if on},
                                float(p('countdown_s', 15.0).value), float(p('min_s', 5.0).value),
                                float(p('max_s', 60.0).value))
            self.start = time.monotonic()
            self.subs = {}
            LOCALIZER2_TOPIC[0] = str(p('localizer2_topic', '/map').value)     # v65: /odometry/map on a saved map
            for key, _, topic in CHECKS:
                if key == 'localizer2':
                    topic = LOCALIZER2_TOPIC[0]
                if key in self.cd.labels:
                    qos = latched if key == 'imu' else (qos_profile_sensor_data if key == 'lidar' else any_publisher)
                    self.subs[key] = self.create_subscription(
                        message_type(key), topic, lambda m, k=key: self.arrived(k, m), qos)
            self.ready_pub = self.create_publisher(Bool, '/startup/ready', latched)
            self.status_pub = self.create_publisher(String, '/startup/status', 5)
            self.marker_pub = self.create_publisher(Marker, '/startup/marker', 2) if Marker else None
            self.ready_pub.publish(Bool(data=False))
            self.last_line = None
            self.last_second = None
            self.hinted = False
            self.clear_marker_at = None
            self.done = False
            self.timer = self.create_timer(0.25, self.tick)
            print('>>>>> HANDS OFF THE CAR until READY: things are starting and the gyro is being zeroed.', flush=True)

        def now(self):
            return time.monotonic() - self.start

        def arrived(self, key, msg):
            if key == 'imu' and not msg.data:
                return
            self.cd.mark(key, self.now())
            sub = self.subs.pop(key, None)
            if sub is not None:
                self.destroy_subscription(sub)

        def marker(self, text, ready, delete=False):
            if self.marker_pub is None:
                return
            m = Marker()
            m.header.frame_id = 'base_link'
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns, m.id = 'startup', 0
            m.type, m.action = Marker.TEXT_VIEW_FACING, (Marker.DELETE if delete else Marker.ADD)
            m.pose.position.z = 0.6
            m.pose.orientation.w = 1.0
            m.scale.z = 0.15
            m.color.r, m.color.g, m.color.b, m.color.a = (0.1, 0.9, 0.2, 1.0) if ready else (1.0, 0.15, 0.1, 1.0)
            m.text = text
            self.marker_pub.publish(m)

        def tick(self):
            t = self.now()
            if self.done:
                if self.clear_marker_at is not None and t >= self.clear_marker_at:
                    self.marker('', True, delete=True)
                    self.clear_marker_at = None
                return
            state, left, missing = self.cd.update(t)
            line = self.cd.line(t)
            second = math.floor(t)
            if line != self.last_line or second != self.last_second:
                self.last_line, self.last_second = line, second
                print('>>>>> ' + line, flush=True)
                self.status_pub.publish(String(data=line))
                if state == 'WAIT':
                    self.marker(f'HANDS OFF {left}' if left is not None else 'HANDS OFF', False)
            hint = self.cd.hint(t)
            if hint and not self.hinted:
                self.hinted = True
                print('>>>>> ' + hint, flush=True)
            if state == 'READY':
                self.done = True
                self.ready_pub.publish(Bool(data=True))
                self.marker('READY', True)
                self.clear_marker_at = t + 5.0
                if missing:
                    self.get_logger().warn('Ready without: ' + ', '.join(missing) + '. Check the launch log for them.')
                for sub in self.subs.values():
                    self.destroy_subscription(sub)
                self.subs = {}

    rclpy.init()
    node = StartupGuard()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
