#!/usr/bin/env python3
"""
navigator_node.py - the navigator on the car.   *** NOT YET RUN ON THE CAR: written without it. ***

The thinking is nav_core.py (tested in simulation by nav_sim.py). This file only connects it to ROS:

    map (OccupancyGrid)  ->  speed allowed per cell          (map_topic, default /map)
                         or, v60, saved_map:=<name>: read straight from /home/projects/maps/<name>/layers.npz
                         (plan_layer cost or lidar). On the car a 1.3-million-cell map sent over ROS never
                         reached this program ("goal ignored: no map yet", 8 Dec), so godspeed_drive uses this.
    goal (PoseStamped)   ->  plan: route, widened, speed     (/goal_pose or /move_base_simple/goal: Foxglove's
                                                              3D panel "Publish pose" sends the second)
    where the car is     <-  TF map -> base_link             (localizer 2 must be running)
    how fast it goes     <-  /odometry/local
    what is in the way   <-  /scan_filtered (the LiDAR with the car's own body removed), turned into
                             map coordinates with TF. The LiDAR sees one flat slice 15 cm up, so also:
                             /camera/obstacles_near   the depth camera's VOTED obstacle cells round the car
                                 (obstacle_grid.py: 3 pictures in a row, about 0.6 s); only where 3 or
                                 more cells lie together. camera_topic:='' switches it off.
                             /people/points           people seen by the terrain network (people.py);
                                 0.5 m of room is kept around each
                             A camera that says nothing for a while is ignored; a silent LiDAR stops the car.
    cancel (v66)         Foxglove "Publish 2D point" (/clicked_point) anywhere, or from a terminal
                             ros2 topic pub --once /clicked_point geometry_msgs/msg/PointStamped "{}"
                         stops the car, forgets the goal and takes the route off Foxglove. A NEW goal
                         needs no cancel first: it replaces the old one. The route also clears on arrival.
    transmitter (v69)    need_rc:=true (godspeed_drive drive:=true): commands only while rc_teleop says ARMED on
                         /rc/state. Throttle or KILL drops the route; silence from rc_teleop stops the car.
    lost (v56)           with wait_located:=true (godspeed_drive does this), no goal is taken and nothing is
                         driven until /lidar_fit/located says the car has found itself on the saved map.
    route_from (v58)     ours (default): our planner. nav2: Nav2's Smac Hybrid-A* planner draws the route (it keeps
                         the turning circle and the car's heading at the start); asked over the action
                         nav2_action (/godspeed/compute_path_to_pose, started by godspeed_drive planner:=nav2).
                         The goal's direction (the drag in Foxglove) is where the car will face at the end.
                         Ours is worked out as well and shown on /navigator/path_ours; if Nav2 gives
                         nothing within 6 s, ours is driven. Ways round obstacles always use ours.
    way round (v56)      when something has stood in the way for 2 s, a new route is planned on the map
                         with everything seen now blocked as well. No way round = it waits and tries
                         again every 5 s. The saved map itself is never changed.
    facing the wrong way a route that leaves more than 70 degrees off the car's nose is SHOWN but not
                         driven (the car cannot turn on the spot and reversing is not written): turn the
                         car and click again.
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
import math, queue
import os
import sys
import threading
import time

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import LaserScan, PointCloud2
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nav_core as nc


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def arrival_heading(xy, start, goal, back=1.5):
    """The direction a route arrives in: over its last `back` metres; without a route, start -> goal."""
    if xy is not None and len(xy) >= 2:
        xy = np.asarray(xy, float)
        d = np.hypot(xy[:, 0] - xy[-1, 0], xy[:, 1] - xy[-1, 1])
        far = np.nonzero(d >= back)[0]
        a = xy[far[-1]] if len(far) else xy[0]
        if np.hypot(*(xy[-1] - a)) > 0.05:
            return math.atan2(xy[-1, 1] - a[1], xy[-1, 0] - a[0])
    return math.atan2(goal[1] - start[1], goal[0] - start[0])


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
        self.replan_after = float(g('replan_after', 2.0))   # s something must stand in the way before a way round is planned
        self.person_room = float(g('person_room', 0.5))     # m kept clear around a person
        self.turn_limit = math.radians(float(g('turn_limit_deg', 70.0)))
        self.map = self.origin = self.follower = self.goal = None
        self.wait_located = bool(g('wait_located', False))
        self.frame = str(g('frame', 'map'))                 # v71: the saved map's frame ('saved' in godspeed_drive)
        self.need_rc = bool(g('need_rc', False))            # v69: drive only while the transmitter node says ARMED
        self.rc_state, self.rc_at = None, None
        if self.need_rc:
            self.create_subscription(String, g('rc_state_topic', '/rc/state'), self.on_rc, 5)
        self.route_from = str(g('route_from', 'ours'))
        self.compare = bool(g('compare', False))            # with Nav2: also work out and show our own route
        self.goal_heading = str(g('goal_heading', 'route'))     # route | click: which way Nav2 makes the car arrive
        self.nav2 = None
        if self.route_from == 'nav2':
            from nav2_msgs.action import ComputePathToPose
            from rclpy.action import ActionClient
            self.ComputePathToPose = ComputePathToPose
            self.nav2 = ActionClient(self, ComputePathToPose, g('nav2_action', '/godspeed/compute_path_to_pose'))
        self.located = not self.wait_located
        self.extra = {}                                     # name -> (points in the map, when): camera obstacles, people
        self.blocked_since = self.tried_at = None
        self.v, self.scan, self.scan_at, self.planning = 0.0, None, None, False
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.saved_map = str(g('saved_map', ''))
        saved_args = (self.saved_map, str(g('plan_layer', 'cost')), str(g('maps_dir', '/home/projects/maps')))
        if not self.saved_map:
            self.create_subscription(OccupancyGrid, g('map_topic', '/map'), self.on_map, latched)
        from geometry_msgs.msg import PointStamped
        self.create_subscription(PointStamped, g('cancel_topic', '/clicked_point'), self.on_cancel, 2)
        for topic in ('/goal_pose', '/move_base_simple/goal'):
            self.create_subscription(PoseStamped, topic, self.on_goal, 1)
        self.create_subscription(Odometry, '/odometry/local', lambda m: setattr(self, 'v', m.twist.twist.linear.x), 5)
        self.create_subscription(LaserScan, g('scan_topic', '/scan_filtered'), self.on_scan, rclpy.qos.qos_profile_sensor_data)
        for name, topic in (('camera', g('camera_topic', '/camera/obstacles_near')), ('people', g('people_topic', '/people/points'))):
            if topic:
                self.create_subscription(PointCloud2, topic, lambda m, name=name: self.on_points(name, m), rclpy.qos.qos_profile_sensor_data)
        if self.wait_located:
            from std_msgs.msg import Bool
            self.create_subscription(Bool, g('located_topic', '/lidar_fit/located'), self.on_located, latched)
            # v61: also the status line lidar_fit sends every second. On the car the latched true never
            # reached this program (8 Dec: "FOUND" at 11:07:13, goals still refused 30 s later).
            self.create_subscription(String, g('fit_status_topic', '/lidar_fit/status'),
                                     lambda m: self.on_located(type('B', (), {'data': m.data.startswith('ON THE SAVED MAP')})()), 5)
        self.out = self.create_publisher(AckermannDriveStamped, '/drive' if self.drive else '/drive_preview', 1)
        # v63: plain (not latched) and sent again every second: on the car, latched messages from this program
        # did not show (the path in Foxglove, 8 Dec), like the latched ones it was sent.
        self.path_pub = self.create_publisher(Path, '/navigator/path', 2)
        self.ours_pub = self.create_publisher(Path, '/navigator/path_ours', 2) if self.nav2 is not None and self.compare else None
        self.status_pub = self.create_publisher(String, '/navigator/status', 5)
        self.shown = {}                                     # publisher -> the last path sent on it, sent again each second
        self.plan_id = 0
        self.results = queue.SimpleQueue()
        self.create_timer(0.05, self.tick)
        self.create_timer(1.0, self.show_again)
        if self.saved_map:
            self.load_saved(*saved_args)
        self.say('ready: %s, top speed %.1f m/s' % ('DRIVING on /drive' if self.drive else 'preview only (/drive_preview)',
                                                   self.car.v_top))

    def say(self, text):
        self.get_logger().info(text)
        self.status_pub.publish(String(data=text))

    def load_saved(self, name, layer, maps_dir):
        """The saved map from its file. layers.npz holds rows of y: [iy, ix]."""
        path = os.path.join(maps_dir, name, 'layers.npz')
        if not os.path.exists(path):
            raise SystemExit('No saved map at %s' % path)
        d = np.load(path)
        if layer not in d.files:
            raise SystemExit('The saved map %s has no %s layer (it has: %s)' % (name, layer, ', '.join(d.files)))
        self.set_map(d[layer].astype(np.int16).T, float(d['resolution']), np.asarray(d['origin'], float)[:2],
                     'saved map %s (%s) read from its file' % (name, layer))

    def on_map(self, msg):
        w, h, cell = msg.info.width, msg.info.height, msg.info.resolution
        cost = np.array(msg.data, dtype=np.int16).reshape(h, w).T          # -> [ix, iy]
        self.set_map(cost, cell, np.array([msg.info.origin.position.x, msg.info.origin.position.y]), 'map')

    def set_map(self, cost, cell, origin, what):
        w, h = cost.shape
        speed = self.car.v_top * (1.0 - self.slow_by_cost * np.clip(cost, 0, 100) / max(self.blocked_at, 1))
        speed[cost >= self.blocked_at] = 0.0
        speed[cost < 0] = 0.0 if self.unknown_blocked else 0.5 * self.car.v_top
        self.origin = np.asarray(origin, float)
        self.map = nc.Map(speed, cell, self.car)
        self.say('%s: %d x %d cells of %.2f m' % (what, w, h, cell))

    def on_scan(self, msg):
        self.scan, self.scan_at = msg, self.get_clock().now()

    def on_rc(self, msg):
        self.rc_state, self.rc_at = msg.data, self.get_clock().now()
        if msg.data != 'ARMED' and (self.follower is not None or self.shown or self.goal is not None):
            self.clear()                                    # the person took the car: no carrying on afterwards
            self.say('the transmitter took over (%s): route dropped. Click the goal again to go on.' % msg.data)

    def on_located(self, msg):
        if bool(msg.data) != self.located:
            self.located = bool(msg.data)
            if not self.located and (self.follower is not None or self.shown or self.goal is not None):
                # v65: lost again: the plan was made from a position that may have been wrong. Stop, forget it,
                # and take it off Foxglove; click the goal again once the car is found.
                self.clear()
            self.say('the car has found itself on the saved map: goals are taken' if self.located else
                     'the car is LOST on the saved map: stopped, its plan dropped, goals are not taken')

    def clear(self):
        """Stop, forget the plan and the goal, take the routes off Foxglove."""
        self.plan_id += 1                                   # a plan still being made is not taken up
        self.follower, self.goal, self.blocked_since = None, None, None
        for pub in list(self.shown):
            empty = Path()
            empty.header.frame_id, empty.header.stamp = self.frame, self.get_clock().now().to_msg()
            pub.publish(empty)
        self.shown = {}
        stop = AckermannDriveStamped()
        stop.header.stamp = self.get_clock().now().to_msg()
        stop.drive.speed, stop.drive.steering_angle = 0.0, 0.0
        self.out.publish(stop)

    def on_cancel(self, msg):
        """v66: Foxglove "Publish 2D point" (/clicked_point), anywhere on the map = cancel."""
        had = self.follower is not None or bool(self.shown)
        self.clear()
        self.say('route cleared: stopped, no goal' if had else 'nothing to clear: there is no route')

    def on_points(self, name, msg):
        """Camera obstacles or people -> points in the map (map-origin removed), remembered with their time."""
        if self.origin is None or msg.point_step < 8:
            return
        xy = np.frombuffer(bytes(msg.data), '<f4').reshape(-1, msg.point_step // 4)[:, :2].astype(float)
        if msg.header.frame_id != self.frame and len(xy):
            at = self.where(msg.header.frame_id)
            if at is None:
                return
            c, s = math.cos(at[2]), math.sin(at[2])
            xy = xy @ np.array([[c, s], [-s, c]]) + at[:2]
        xy = nc.dense(xy, 0.15, 3) if name == 'camera' else nc.ring(xy, self.person_room)
        self.extra[name] = (xy.reshape(-1, 2) - self.origin, self.get_clock().now())

    def where(self, frame='base_link'):
        """(x, y, yaw) of a frame in the map, or None if TF does not have it fresh."""
        try:
            t = self.tf.lookup_transform(self.frame, frame, Time())
        except Exception:
            return None
        age = (self.get_clock().now() - Time.from_msg(t.header.stamp)).nanoseconds * 1e-9
        if age > 0.5:
            return None
        return t.transform.translation.x, t.transform.translation.y, yaw_of(t.transform.rotation)

    def on_goal(self, msg):
        if msg.header.frame_id not in (self.frame, ''):
            self.say('goal ignored: it was given in the frame "%s". In Foxglove set the 3D panel\'s display frame to %s.'
                     % (msg.header.frame_id, self.frame))
            return
        if not self.located:
            self.say('goal ignored: the car has not found itself on the saved map yet. Drive it 8 to 20 m by RC past walls, '
                     'or click where it stands with Publish 2D pose estimate.')
            return
        if not self.rc_ok():
            self.say('goal ignored: the transmitter is %s. Put SA on RUN and centre the throttle first.' % (self.rc_state or 'not heard'))
            return
        here = self.where()
        if self.map is None or here is None or self.planning:
            self.say('goal ignored: %s' % ('no map yet' if self.map is None else 'position unknown' if here is None
                                           else 'still planning the last one'))
            return
        goal = np.array([msg.pose.position.x, msg.pose.position.y]) - self.origin
        start = np.array(here[:2]) - self.origin
        room = float(self.map.clearance(goal[None])[0])
        if room < 0.0:                                      # v68: say why, instead of "no way to that goal"
            self.say('goal ignored: that spot is %s. Click on open (white) floor.' % (
                'outside the mapped floor or on an obstacle' if room < -self.car.radius + 0.03 else
                'only %.2f m from something on the map; the car needs %.2f m' % (room + self.car.radius, self.car.radius)))
            return
        start, moved = self.free_start(start)
        if start is None:
            self.say('goal ignored: the car stands where the saved map shows something within %.2f m of it, and there is no '
                     'clear spot within 1 m. Drive it a little into the open and click again.' % self.car.radius)
            return
        if moved > 0.0:
            self.say('the car stands too close to something on the saved map: planning from the clear spot %.2f m away' % moved)
        self.start_now = start
        if math.hypot(*(goal - start)) < 0.5:
            self.say('goal ignored: it is under 0.5 m from the car')
            return
        self.planning, self.follower, self.goal, self.blocked_since = True, None, goal, None
        self.plan_id += 1
        for pub in list(self.shown):                        # the old routes go at once, not when the new one is ready
            empty = Path()
            empty.header.frame_id, empty.header.stamp = self.frame, self.get_clock().now().to_msg()
            pub.publish(empty)
        self.shown = {}
        self.goal_msg = msg
        self.say('goal received: x %.1f, y %.1f. Planning%s...' % (msg.pose.position.x, msg.pose.position.y,
                                                                  ' (asking Nav2)' if self.nav2 is not None else ''))
        threading.Thread(target=self.make_plan, args=(self.plan_id, self.map, start, goal, here[2]), daemon=True).start()

    def free_start(self, start, reach=1.0, step=0.05):
        """v73: the car's spot, or the nearest spot within reach that the planners accept (clear of the saved
        map's walls by the car's radius). On the car Nav2 refused to plan: "Start occupied" (8 Dec). -> (point, m moved)"""
        if self.map.clearance(start[None])[0] >= self.car.ground_pad + 0.05:
            return start, 0.0
        r = np.arange(step, reach + 1e-9, step)
        a = np.radians(np.arange(0, 360, 10))
        cand = start + np.stack([np.outer(r, np.cos(a)).ravel(), np.outer(r, np.sin(a)).ravel()], axis=1)
        ok = self.map.clearance(cand) >= self.car.ground_pad + 0.05     # our route search keeps this much more room
        if not ok.any():
            return None, 0.0
        best = cand[ok][np.argmin(np.hypot(*(cand[ok] - start).T))]
        return best, float(math.hypot(*(best - start)))

    def make_plan(self, mine, m, start, goal, yaw, around=None):
        """around: the points seen now, when this is a way round something (the old plan stays if none is found).
        v67, with Nav2: Nav2 is asked FIRST (it answers in a few hundredths of a second) and its route is shown
        and followed at once; ours is worked out afterwards, for comparison only. Before, ours came first and
        took 3 to 4 s on the Pi."""

        try:
            if around is not None:
                m = nc.with_obstacles(m, around, start)
            note, raw = '', None
            if self.nav2 is not None and around is None:
                t1 = time.monotonic()
                try:
                    raw = nc.route(m, start, goal)          # quick: only for the direction to arrive in
                except Exception:
                    raw = None
                theirs, why = self.ask_nav2(m, raw, start, goal)
                self.say('Nav2: %s in %.1f s' % ('a route' if theirs is not None else 'nothing (%s)' % why, time.monotonic() - t1))
                if theirs is not None:
                    self.results.put((self.adopt, theirs, start, yaw, None, '', mine))
                    if not self.compare:                    # v67 (you asked): Nav2 alone, ours is not worked out
                        return
                    t0 = time.monotonic()                   # ours, to compare: the car is already on its way
                    try:
                        ours = nc.plan(m, start, goal, raw=raw)[0] if raw is not None else None
                    except Exception as e:
                        ours = None
                        self.get_logger().error('our planner failed: %s: %s' % (type(e).__name__, e))
                    if ours is not None and self.ours_pub is not None and mine == self.plan_id:
                        self.results.put((self.show, self.ours_pub, ours.xy, mine))
                    self.say('ours, to compare: %s (worked out in %.1f s)' % (
                        'none found' if ours is None else '%.0f m, about %.0f s' % (ours.length, ours.time), time.monotonic() - t0))
                    return
                note = ' (NAV2 GAVE NO ROUTE: %s; this is ours)' % why
            t0 = time.monotonic()
            best, plans = nc.plan(m, start, goal, raw=raw)
            if around is None:
                self.say('our route: %s in %.1f s' % ('none found' if best is None else '%.0f m' % best.length, time.monotonic() - t0))
            if best is None:
                self.say('no way round what is in the way: waiting' if around is not None else 'no way to that goal on this map')
                return
            self.results.put((self.adopt, best, start, yaw, around, note, mine))
        except Exception as e:                              # v59: say it, do not go silent
            import traceback
            self.get_logger().error(traceback.format_exc())
            self.say('PLANNING FAILED: %s: %s (full error in the launch terminal)' % (type(e).__name__, e))
        finally:
            self.results.put(None)

    def adopt(self, best, start, yaw, around, note, mine):
        """Show a plan and start following it (unless it was cancelled meanwhile, or leaves behind the car)."""
        if mine != self.plan_id:
            self.say('that plan was cancelled while it was being made')
            return False
        if best.tightest < 0.95 * self.car.min_turn_radius:
            note += ' WARNING: it has a %.1f m turn, tighter than the car can steer (%.2f m): it will run wide there' % (
                best.tightest, self.car.min_turn_radius)
        off = nc.heading_off(best.xy, start[0], start[1], yaw)
        if around is not None and off > self.turn_limit:
            self.say('the way round starts %.0f deg off the car\'s nose: waiting' % math.degrees(off))
            return False
        self.show(self.path_pub, best.xy)
        if off > self.turn_limit:
            self.say('PATH SHOWN, NOT DRIVEN: it leaves %.0f deg off the car\'s nose. Turn the car to face along it and click again.'
                     % math.degrees(off))
            return False
        self.follower = nc.Follower(self.car, best)
        self.say(('way round, ' if around is not None else '') + 'plan: %s %s, %.0f m, about %.0f s, tightest turn %.1f m, nearest wall %.2f m%s' %
                 (best.name, 'route' if best.name == 'nav2' else 'line', best.length, best.time, best.tightest, best.min_clearance, note))
        return True

    def show(self, pub, xy):
        self.shown[pub] = xy
        pub.publish(self.path_msg(xy))

    def show_again(self):
        for pub, xy in list(self.shown.items()):
            pub.publish(self.path_msg(xy))

    def path_msg(self, xy):
        path = Path()
        path.header.frame_id, path.header.stamp = self.frame, self.get_clock().now().to_msg()
        for x, y in xy[::3] + self.origin:
            p = PoseStamped()
            p.header = path.header
            p.pose.position.x, p.pose.position.y, p.pose.orientation.w = float(x), float(y), 1.0
            path.poses.append(p)
        return path

    def ask_nav2(self, m, ours=None, start=None, goal=None, wait=6.0):     # ours: our route's points, or None
        """Nav2's planner -> (Plan, None) or (None, why). Runs in the planning thread; ROS spins in the main one.
        v64: unless goal_heading:=click, the car is asked to arrive facing the way OUR route arrives (or, without
        one, straight from the car to the goal), not the way the Foxglove arrow was dragged: Nav2 keeps the
        arrival direction exactly, and for a goal near the car a dragged arrow made it loop (8 Dec)."""
        if not self.nav2.wait_for_server(timeout_sec=2.0):
            return None, 'its planner is not running (/godspeed/compute_path_to_pose)'
        req = self.ComputePathToPose.Goal()
        req.goal = self.goal_msg
        req.goal.header.frame_id = self.frame
        if self.goal_heading != 'click' and goal is not None:
            yaw = arrival_heading(ours, start, goal)
            req.goal.pose.orientation.x = req.goal.pose.orientation.y = 0.0
            req.goal.pose.orientation.z, req.goal.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        req.planner_id = 'GridBased'
        req.use_start = start is not None                    # v73: from our (possibly nudged) start, else where TF says
        if start is not None:
            from geometry_msgs.msg import PoseStamped
            ps = PoseStamped()
            ps.header.frame_id = self.frame
            ps.header.stamp = self.get_clock().now().to_msg()
            ps.pose.position.x, ps.pose.position.y = float(start[0] + self.origin[0]), float(start[1] + self.origin[1])
            here = self.where()
            yaw0 = here[2] if here is not None else 0.0
            ps.pose.orientation.z, ps.pose.orientation.w = math.sin(yaw0 / 2), math.cos(yaw0 / 2)
            req.start = ps
        done, box = threading.Event(), {}

        def got_result(f):
            box['result'] = f.result()
            done.set()

        def accepted(f):
            h = f.result()
            if h is None or not h.accepted:
                done.set()
                return
            h.get_result_async().add_done_callback(got_result)
        self.nav2.send_goal_async(req).add_done_callback(accepted)
        if not done.wait(wait):
            return None, 'no answer within %.0f s' % wait
        r = box.get('result')
        poses = getattr(getattr(r, 'result', None), 'path', None)
        poses = getattr(poses, 'poses', [])
        if not poses:
            return None, 'it found no route' + (' (%s)' % r.result.error_msg if r is not None and getattr(r.result, 'error_msg', '') else '')
        pts = np.array([[p.pose.position.x, p.pose.position.y] for p in poses]) - self.origin
        plan = nc.plan_along(m, pts)
        if plan is None:
            return None, 'its route runs into something on our map'
        return plan, None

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
        pts = [np.column_stack([at[0] + r[ok] * np.cos(a[ok]), at[1] + r[ok] * np.sin(a[ok])]) - self.origin]
        self.sources = [('the LiDAR', pts[0])]
        now = self.get_clock().now()
        for name, limit in (('camera', 0.5), ('people', 1.0)):          # the camera's word counts while it is fresh
            if name in self.extra and (now - self.extra[name][1]).nanoseconds * 1e-9 < limit:
                pts.append(self.extra[name][0])
                self.sources.append(('the depth camera' if name == 'camera' else 'a person', pts[-1]))
        return np.vstack(pts)

    def rc_ok(self):
        if not self.need_rc:
            return True
        return (self.rc_state == 'ARMED' and self.rc_at is not None
                and 0 <= (self.get_clock().now() - self.rc_at).nanoseconds <= 500_000_000)

    def tick(self):
        # Only the ROS timer installs routes. Discard callbacks from cancelled plans.
        if (self.goal is not None or self.follower is not None or self.shown) and (
                not self.located or not self.rc_ok()):
            self.clear()
            self.say('Route cancelled: check localization and RC, then send a new goal.')
        while not self.results.empty():
            item = self.results.get()
            if item is None:
                self.planning = False
            elif item[-1] == self.plan_id and self.located and self.rc_ok():
                if item[0] == self.show:
                    self.show(*item[1:-1])
                else:
                    self.adopt(*item[1:])
        speed, steer, why = 0.0, 0.0, None
        f, here = self.follower, self.where()
        if f is None:
            why = None                                      # nothing to do: stay quiet
        elif here is None:
            why = 'position lost'
        elif not self.located:
            why = 'lost on the saved map'
        elif not self.rc_ok():
            why = 'stopped: RC unavailable or not armed'
        else:
            pts = self.seen()
            x, y = here[0] - self.origin[0], here[1] - self.origin[1]
            if pts is None:
                why = 'LiDAR silent'
            elif f.nearest(x, y)[1] > 1.5:
                why = 'more than 1.5 m off the path: send the goal again'
            elif f.done(x, y, self.v):
                self.clear()
                why = 'arrived'
            else:
                speed, steer = f.step(x, y, here[2], abs(self.v), seen=pts,
                                      known=lambda p: self.map.at(self.map.dist, p) < 0.30)
                why = 'stopped: something in the way, seen by ' + self.who(f) if f.blocked else None
                self.way_round(f.blocked, (x, y), here[2], pts)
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


    def who(self, f):
        """Which sensor sees what is nearest the next 3 m of the path."""
        piece = f.plan.xy[f.i:f.i + 30:2]
        best = min(((np.hypot(p[:, None, 0] - piece[None, :, 0], p[:, None, 1] - piece[None, :, 1]).min(), name)
                    for name, p in self.sources if len(p)), default=(0, 'nothing'))
        return best[1]

    def way_round(self, blocked, here, yaw, pts):
        """Blocked for replan_after seconds -> plan again with what is seen now; again every 5 s."""
        now = self.get_clock().now().nanoseconds * 1e-9
        if not blocked:
            self.blocked_since = self.tried_at = None
            return
        if self.blocked_since is None:
            self.blocked_since = now
        if now - self.blocked_since < self.replan_after or self.planning or self.goal is None:
            return
        if self.tried_at is not None and now - self.tried_at < 5.0:
            return
        self.tried_at, self.planning = now, True
        threading.Thread(target=self.make_plan, args=(self.plan_id, self.map, np.array(here), self.goal, yaw, pts), daemon=True).start()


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
