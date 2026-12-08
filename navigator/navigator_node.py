#!/usr/bin/env python3
"""
navigator_node.py - the navigator on the car.   *** NOT YET RUN ON THE CAR: written without it. ***

The thinking is nav_core.py (tested in simulation by nav_sim.py). This file only connects it to ROS:

    map (OccupancyGrid)  ->  speed allowed per cell          (map_topic, default /map)
    goal (PoseStamped)   ->  plan: route, widened, speed     (/goal_pose or /move_base_simple/goal: Foxglove's
                                                              3D panel "Publish pose" sends the second)
    where the car is     <-  TF map -> base_link             (localizer 2 must be running)
    how fast it goes     <-  /odometry/local
    what is in the way   <-  /scan_filtered (the LiDAR with the car's own body removed), turned into
                             map coordinates with TF
    out                  ->  AckermannDriveStamped           (see SAFE BY DEFAULT)
                             /navigator/path (for Foxglove), /navigator/status (text)

SAFE BY DEFAULT
    drive:=false (the default): commands go to /drive_preview, which nothing listens to. The car does
    not move; you can watch the path and the commands in Foxglove.
    drive:=true: commands go to /drive, the mux's "navigation" input (priority 10). The RC transmitter
    (/teleop, priority 100) always wins, so holding the RC stops it.
    top_speed defaults to 1.5 m/s. Raise it only after it has driven well at that.
    It commands zero when: there is no plan, the position is older than 0.5 s, the LiDAR is silent for
    0.5 s, something is in the way, or the car is more than 1.5 m off its path.

Run (in the container, in a second terminal, after the usual launch with localizer2:=true):
    python3 /home/projects/final_project/navigator/navigator_node.py --ros-args -p drive:=false
Send a goal from a third terminal (x, y in metres on the map; the car starts at 0, 0 facing +x):
    ros2 topic pub --once /goal_pose geometry_msgs/msg/PoseStamped "{header: {frame_id: map}, pose: {position: {x: 3.0, y: 0.0}, orientation: {w: 1.0}}}"
Watch in Foxglove: /navigator/path (3D panel), /navigator/status and /drive_preview (Raw Messages panel).
(Clicking a goal in Foxglove needs the launch started with foxglove_readonly:=false, which also lets
anyone on the same network publish to the car. Phone hotspot only.)
"""
import math
import os
import sys
import threading

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nav_core as nc


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Navigator(Node):
    def __init__(self):
        super().__init__('navigator')
        g = lambda name, default: self.declare_parameter(name, default).value
        self.drive = bool(g('drive', False))
        self.blocked_at = int(g('blocked_at', 65))          # map cells at or above this (0-100) are blocked
        self.unknown_blocked = bool(g('unknown_blocked', True))
        self.slow_by_cost = float(g('slow_by_cost', 0.6))   # a cell just under blocked_at allows this much less speed
        self.car = nc.Car()
        self.car.v_top = float(g('top_speed', 1.5))
        self.car.a_lat = float(g('side_grip', self.car.a_lat))
        self.car.a_acc = float(g('accel', self.car.a_acc))
        self.car.a_brake = float(g('brake', self.car.a_brake))
        self.car.radius = float(g('car_radius', self.car.radius))
        self.map = self.origin = self.follower = None
        self.v, self.scan, self.scan_at, self.planning = 0.0, None, None, False
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, g('map_topic', '/map'), self.on_map, latched)
        for topic in ('/goal_pose', '/move_base_simple/goal'):
            self.create_subscription(PoseStamped, topic, self.on_goal, 1)
        self.create_subscription(Odometry, '/odometry/local', lambda m: setattr(self, 'v', m.twist.twist.linear.x), 5)
        self.create_subscription(LaserScan, g('scan_topic', '/scan_filtered'), self.on_scan, rclpy.qos.qos_profile_sensor_data)
        self.out = self.create_publisher(AckermannDriveStamped, '/drive' if self.drive else '/drive_preview', 1)
        self.path_pub = self.create_publisher(Path, '/navigator/path', latched)
        self.status_pub = self.create_publisher(String, '/navigator/status', 1)
        self.create_timer(0.05, self.tick)
        self.say('ready: %s, top speed %.1f m/s' % ('DRIVING on /drive' if self.drive else 'preview only (/drive_preview)',
                                                   self.car.v_top))

    def say(self, text):
        self.get_logger().info(text)
        self.status_pub.publish(String(data=text))

    def on_map(self, msg):
        w, h, cell = msg.info.width, msg.info.height, msg.info.resolution
        cost = np.array(msg.data, dtype=np.int16).reshape(h, w).T          # -> [ix, iy]
        speed = self.car.v_top * (1.0 - self.slow_by_cost * np.clip(cost, 0, 100) / max(self.blocked_at, 1))
        speed[cost >= self.blocked_at] = 0.0
        speed[cost < 0] = 0.0 if self.unknown_blocked else 0.5 * self.car.v_top
        self.origin = np.array([msg.info.origin.position.x, msg.info.origin.position.y])
        self.map = nc.Map(speed, cell, self.car)
        self.say('map: %d x %d cells of %.2f m' % (w, h, cell))

    def on_scan(self, msg):
        self.scan, self.scan_at = msg, self.get_clock().now()

    def where(self, frame='base_link'):
        """(x, y, yaw) of a frame in the map, or None if TF does not have it fresh."""
        try:
            t = self.tf.lookup_transform('map', frame, Time())
        except Exception:
            return None
        age = (self.get_clock().now() - Time.from_msg(t.header.stamp)).nanoseconds * 1e-9
        if age > 0.5:
            return None
        return t.transform.translation.x, t.transform.translation.y, yaw_of(t.transform.rotation)

    def on_goal(self, msg):
        here = self.where()
        if self.map is None or here is None or self.planning:
            self.say('goal ignored: %s' % ('no map yet' if self.map is None else 'position unknown' if here is None
                                           else 'still planning the last one'))
            return
        goal = np.array([msg.pose.position.x, msg.pose.position.y]) - self.origin
        start = np.array(here[:2]) - self.origin
        self.planning, self.follower = True, None
        threading.Thread(target=self.make_plan, args=(self.map, start, goal), daemon=True).start()

    def make_plan(self, m, start, goal):
        try:
            best, plans = nc.plan(m, start, goal)
            if best is None:
                self.say('no way to that goal on this map')
                return
            path = Path()
            path.header.frame_id, path.header.stamp = 'map', self.get_clock().now().to_msg()
            for x, y in best.xy[::3] + self.origin:
                p = PoseStamped()
                p.header = path.header
                p.pose.position.x, p.pose.position.y, p.pose.orientation.w = float(x), float(y), 1.0
                path.poses.append(p)
            self.path_pub.publish(path)
            self.follower = nc.Follower(self.car, best)
            self.say('plan: %s line, %.0f m, about %.0f s, tightest turn %.1f m, nearest wall %.2f m' %
                     (best.name, best.length, best.time, best.tightest, best.min_clearance))
        finally:
            self.planning = False

    def seen(self):
        """LiDAR points in map coordinates (map-origin removed), or None if the LiDAR is silent."""
        if self.scan is None or (self.get_clock().now() - self.scan_at).nanoseconds * 1e-9 > 0.5:
            return None
        at = self.where(self.scan.header.frame_id)
        if at is None:
            return None
        r = np.array(self.scan.ranges, dtype=float)
        a = self.scan.angle_min + np.arange(len(r)) * self.scan.angle_increment + at[2]
        ok = np.isfinite(r) & (r > max(self.scan.range_min, 0.15)) & (r < 8.0)
        return np.column_stack([at[0] + r[ok] * np.cos(a[ok]), at[1] + r[ok] * np.sin(a[ok])]) - self.origin

    def tick(self):
        speed, steer, why = 0.0, 0.0, None
        f, here = self.follower, self.where()
        if f is None:
            why = None                                      # nothing to do: stay quiet
        elif here is None:
            why = 'position lost'
        else:
            pts = self.seen()
            x, y = here[0] - self.origin[0], here[1] - self.origin[1]
            if pts is None:
                why = 'LiDAR silent'
            elif f.nearest(x, y)[1] > 1.5:
                why = 'more than 1.5 m off the path: send the goal again'
            elif f.done(x, y, self.v):
                self.follower, why = None, 'arrived'
            else:
                speed, steer = f.step(x, y, here[2], abs(self.v), seen=pts,
                                      known=lambda p: self.map.at(self.map.dist, p) < 0.30)
                why = 'stopped: something in the way' if f.blocked else None
        if why and why != getattr(self, 'last_why', None):
            self.say(why)
        self.last_why = why
        if f is None and why is None:
            return                                          # no plan: publish nothing, so the mux falls back to the RC
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.drive.speed = float(speed / self.car.speed_scale)   # the car goes 4.6% faster than commanded (wheel calibration)
        msg.drive.steering_angle = float(steer)
        self.out.publish(msg)


def main():
    rclpy.init()
    node = Navigator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()


if __name__ == '__main__':
    main()
