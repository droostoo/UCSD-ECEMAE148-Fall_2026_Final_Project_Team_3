#!/usr/bin/env python3
"""
obstacle_grid.py - what the camera's depth says is standing on the ground, as a map layer.

    depth image (/oak/stereo/image_raw) + camera info + TF (map <- camera)
        -> /camera/obstacle_grid     nav_msgs/OccupancyGrid, 10 cm cells, frame map
                                     100 = obstacle, 0 = seen and clear, -1 = not known
        -> /camera/obstacle_points   this frame's obstacle points (for the 3D view)
        -> /camera/profile_grid      ramps, steps, stairs and drops (profile: true; depth_terrain.py
                                     has the coding: 0 flat, 20-60 ramp, 80 ground not seen,
                                     99 step or stairs up, 100 drop or stairs down)

Started by godspeed.launch.py camera:=true camera_grid:=true. Settings: config/fusion.yaml.

Why a grid and not the raw points: single depth frames are noisy (a point 4 m away is about
four times noisier than one 2 m away, and pixels at edges flicker), so stacking raw points
gives a fuzzy cloud. Here a cell only becomes an obstacle after several frames agree, and
is cleared again when the camera later sees past it or sees ground there.

How a point is judged: its height above the ground. The ground is NOT looked for in the
image: indoors a plain floor returns no depth at all (depth check, 2 Dec). The ground is
where the car's wheels are, so the height comes from where the camera sits on the car
(the calibrated mount) and where the car is on the map.
    lower than drop_depth below the ground      ignored (reflections, noise)
    within the ground band                       ground
    above it, up to max_height                   obstacle
    higher                                       ignored (the car fits under it)
The ground band widens with distance (ground_tol + ground_slope x distance): a 1 degree
error in the camera's tilt is 7 cm at 4 m. So low things are only caught close up: about
8 cm at 1 m, 14 cm at 3 m. Braking and bumps tilt the car more than that; until the IMU's
tilt is used here, expect false obstacles on textured ground under hard braking.
"""
import math

import numpy as np

UNKNOWN, CLEAR, OBSTACLE = -1, 0, 100


class ObstacleGrid:
    """The voting grid. Everything here is plain numpy, no ROS."""

    def __init__(self, size_m=100.0, cell=0.10, min_range=0.35, max_range=4.0,
                 ground_tol=0.05, ground_slope=0.03, max_height=0.60, drop_depth=0.15,
                 min_points=3, hit=0.7, miss=0.35, clear_margin=0.30,
                 occupied_at=1.5, top=4.0, bottom=-2.0, through_miss=None):
        self.cell = cell
        self.n = int(round(size_m / cell))
        self.min_range, self.max_range = min_range, max_range
        self.ground_tol, self.ground_slope = ground_tol, ground_slope
        self.max_height, self.drop_depth = max_height, drop_depth
        self.min_points = min_points
        self.hit, self.miss, self.clear_margin = hit, miss, clear_margin
        self.through_miss = miss if through_miss is None else through_miss      # vote against when seen PAST (not ground seen)
        self.occupied_at, self.top, self.bottom = occupied_at, top, bottom
        self.score = np.zeros((self.n, self.n), np.float32)     # > occupied_at = obstacle
        self.seen = np.zeros((self.n, self.n), bool)            # ever judged at all
        self.origin = None                                       # map x, y of the grid's corner
        self.outside = 0

    def cells(self, xy):
        ij = np.floor((xy - self.origin) / self.cell).astype(np.int64)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < self.n) & (ij[:, 1] >= 0) & (ij[:, 1] < self.n)
        return ij, ok

    def classify(self, points, cam_xy):
        """points = (N, 3) in the map frame, z = height above the ground.
        -> (distance from the camera along the ground, is_ground, is_obstacle)"""
        dist = np.hypot(points[:, 0] - cam_xy[0], points[:, 1] - cam_xy[1])
        in_range = (dist >= self.min_range) & (dist <= self.max_range)
        band = self.ground_tol + self.ground_slope * dist
        z = points[:, 2]
        ground = in_range & (z >= -self.drop_depth) & (z <= band)
        obstacle = in_range & (z > band) & (z <= self.max_height)
        return dist, ground, obstacle

    def update(self, points, cam_xy):
        """One depth frame. Returns the obstacle points of this frame (for viewing)."""
        if self.origin is None:
            self.origin = np.asarray(cam_xy, np.float64) - 0.5 * self.n * self.cell
        if points.shape[0] == 0:
            return points
        dist, ground, obstacle = self.classify(points, cam_xy)

        def counted(mask):
            ij, ok = self.cells(points[mask][:, :2])
            self.outside += int((~ok).sum())
            flat = ij[ok, 0] * self.n + ij[ok, 1]
            if flat.size == 0:
                return np.zeros(0, np.int64)
            cells, counts = np.unique(flat, return_counts=True)
            return cells[counts >= self.min_points]

        hit = counted(obstacle)
        gnd = counted(ground)
        valid = np.isfinite(dist) & (dist >= self.min_range)
        far = None
        if valid.any():
            bearing = np.arctan2(points[valid, 1] - cam_xy[1], points[valid, 0] - cam_xy[0])
            far = far_by_bearing(bearing, dist[valid])
        self.apply(hit, gnd, far, cam_xy, 0.0)
        return points[obstacle]

    def update_counts(self, obst_xy, obst_n, gnd_xy, gnd_n, far, cam_xy, yaw):
        """One depth picture already counted into cells on the car (map_pack.py): cell centres on the map with
        the number of obstacle / ground points in each, and `far` = the furthest reading per 2 degrees of
        bearing RELATIVE TO THE CAR (far_by_bearing), the car heading `yaw` on the map."""
        if self.origin is None:
            self.origin = np.asarray(cam_xy, np.float64) - 0.5 * self.n * self.cell

        def counted(xy, n):
            if not len(xy):
                return np.zeros(0, np.int64)
            ij, ok = self.cells(np.asarray(xy, np.float64))
            self.outside += int(np.asarray(n)[~ok].sum())
            flat = ij[ok, 0] * self.n + ij[ok, 1]
            cells, inv = np.unique(flat, return_inverse=True)
            total = np.bincount(inv, weights=np.asarray(n, np.float64)[ok])
            return cells[total >= self.min_points]

        self.apply(counted(obst_xy, obst_n), counted(gnd_xy, gnd_n), far, cam_xy, yaw)

    def apply(self, hit, gnd, far, cam_xy, yaw):
        """The votes of one picture. hit, gnd: flat cell numbers. far: furthest reading per bearing bin, the
        bearings measured from the direction `yaw` (0 = map axes)."""
        gnd = np.setdiff1d(gnd, hit, assume_unique=True)
        score, seen = self.score.reshape(-1), self.seen.reshape(-1)
        score[hit] = np.minimum(score[hit] + self.hit, self.top)
        score[gnd] = np.maximum(score[gnd] - self.miss, self.bottom)
        seen[hit] = True
        seen[gnd] = True

        # Seen past: an obstacle cell that this frame looked straight through (something
        # further away was measured in the same direction) and that got no hit loses votes.
        if far is not None:
            cand = np.flatnonzero(score > 0.0)
            if cand.size:
                cand = np.setdiff1d(cand, hit, assume_unique=True)
                cx = self.origin[0] + (cand // self.n + 0.5) * self.cell - cam_xy[0]
                cy = self.origin[1] + (cand % self.n + 0.5) * self.cell - cam_xy[1]
                rng = np.hypot(cx, cy)
                b = np.floor((np.arctan2(cy, cx) - yaw + math.pi) / math.radians(2.0)).astype(np.int64) % 180
                through = (rng >= self.min_range) & (rng + self.clear_margin < far[b])
                score[cand[through]] = np.maximum(score[cand[through]] - self.through_miss, self.bottom)

    def occupancy(self):
        """-> (data int8 [rows y, cols x], corner x, corner y) cropped to what has been judged, or None."""
        if self.origin is None or not self.seen.any():
            return None
        xs = np.flatnonzero(self.seen.any(axis=1))
        ys = np.flatnonzero(self.seen.any(axis=0))
        x0, x1, y0, y1 = xs[0], xs[-1] + 1, ys[0], ys[-1] + 1
        score, seen = self.score[x0:x1, y0:y1], self.seen[x0:x1, y0:y1]
        out = np.full(score.shape, UNKNOWN, np.int8)
        out[score < 0.0] = CLEAR                   # more ground votes than obstacle votes
        out[score > self.occupied_at] = OBSTACLE   # (a few obstacle votes, not yet enough: still unknown)
        return out.T.copy(), self.origin[0] + x0 * self.cell, self.origin[1] + y0 * self.cell

    def near(self, xy, reach=5.0):
        """Centres (n, 2) of the cells voted an obstacle within `reach` metres of xy: what a navigator
        needs now, without waiting for the whole grid to be sent.                     (new in v56)"""
        if self.origin is None:
            return np.zeros((0, 2))
        i0, j0 = int((xy[0] - self.origin[0]) / self.cell), int((xy[1] - self.origin[1]) / self.cell)
        k = int(reach / self.cell)
        a, b = max(0, i0 - k), max(0, j0 - k)
        i, j = np.nonzero(self.score[a:i0 + k + 1, b:j0 + k + 1] > self.occupied_at)
        return np.column_stack([self.origin[0] + (a + i + 0.5) * self.cell, self.origin[1] + (b + j + 0.5) * self.cell])

    def obstacle_cells(self):
        return int((self.score > self.occupied_at).sum())


def far_by_bearing(bearing, dist):
    """The furthest reading in each of 180 two-degree directions -> float32 (180,)."""
    bins = np.floor((np.asarray(bearing) + math.pi) / math.radians(2.0)).astype(np.int64) % 180
    far = np.zeros(180, np.float32)
    np.maximum.at(far, bins, np.asarray(dist, np.float32))
    return far


def quat_to_matrix(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def main():
    import time

    import rclpy
    from nav_msgs.msg import OccupancyGrid
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, Image, PointCloud2
    from tf2_ros import Buffer, TransformListener

    from depth_cloud import depth_to_metres, depth_to_points, make_cloud, scaled_intrinsics

    class ObstacleGridNode(Node):
        def __init__(self):
            super().__init__('obstacle_grid')
            p = self.declare_parameter
            self.frames = [p('grid_frame', 'map').value, p('fallback_frame', 'odom').value]
            self.step = max(1, int(p('decimation', 4).value))
            self.period = 1.0 / max(0.1, float(p('max_rate_hz', 5.0).value))
            self.grid = ObstacleGrid(
                size_m=float(p('size_m', 100.0).value), cell=float(p('cell', 0.10).value),
                min_range=float(p('min_range', 0.35).value), max_range=float(p('max_range', 4.0).value),
                ground_tol=float(p('ground_tol', 0.05).value), ground_slope=float(p('ground_slope', 0.03).value),
                max_height=float(p('max_height', 0.60).value), drop_depth=float(p('drop_depth', 0.15).value),
                min_points=int(p('min_points', 3).value), hit=float(p('hit', 0.7).value),
                miss=float(p('miss', 0.35).value), occupied_at=float(p('occupied_at', 1.5).value),
                through_miss=float(p('through_miss', 0.35).value), clear_margin=float(p('clear_margin', 0.30).value))
            self.pgrid = self.profiler = self.base_cam = None
            self.base_frame = p('base_frame', 'base_link').value
            profile_topic = p('profile_topic', '/camera/profile_grid').value
            if bool(p('profile', True).value):
                try:
                    import depth_terrain
                    import terrain_profile
                    self.profiler = terrain_profile.TerrainProfile(max_range=self.grid.max_range,
                                                                   ground_bias_deg=float(p('ground_bias_deg', 0.0).value))
                    self.pitch = 0.0                         # the car's nose-up tilt (imu_attitude.py), for ramps
                    try:
                        from std_msgs.msg import Float32
                        self.create_subscription(Float32, p('pitch_topic', '/car/pitch_deg').value,
                                                 lambda m: setattr(self, 'pitch', math.radians(m.data)), 10)
                    except Exception:                        # without it ramps are judged against the car, as before
                        pass
                    self.pgrid = depth_terrain.ProfileGrid(size_m=self.grid.n * self.grid.cell, cell=self.grid.cell)
                    self.profile_pub = self.create_publisher(OccupancyGrid, profile_topic, 2)
                except Exception as e:                       # the obstacle grid must not die with it
                    self.get_logger().error(f'Slopes and drops layer NOT started: {e}')
            self.info = None
            self.last = 0.0
            self.used = self.skipped = 0
            self.frame_used = None
            self.first_try = None
            self.frame_wait = float(p('frame_wait_s', 15.0).value)
            self.told = set()
            self.tf = Buffer()
            self.listener = TransformListener(self.tf, self)
            self.grid_pub = self.create_publisher(OccupancyGrid, p('grid_topic', '/camera/obstacle_grid').value, 2)
            self.points_pub = self.create_publisher(PointCloud2, p('points_topic', '/camera/obstacle_points').value, 2)
            self.near_pub = self.create_publisher(PointCloud2, p('near_topic', '/camera/obstacles_near').value, 2)   # v56: for the navigator
            self.near_reach = float(p('near_reach', 5.0).value)
            self.create_subscription(CameraInfo, p('info_topic', '/oak/stereo/camera_info').value,
                                     lambda m: setattr(self, 'info', m), qos_profile_sensor_data)
            self.create_subscription(Image, p('depth_topic', '/oak/stereo/image_raw').value,
                                     self.on_depth, qos_profile_sensor_data)
            self.create_timer(1.0, self.publish_grid)
            self.create_timer(10.0, self.report)
            self.get_logger().info(
                f'Camera obstacle grid: {self.grid.cell * 100:.0f} cm cells, depth used from '
                f'{self.grid.min_range} to {self.grid.max_range} m, up to {1.0 / self.period:.0f} frames a second.')

        def once(self, key, text):
            if key not in self.told:
                self.told.add(key)
                self.get_logger().warn(text)

        def transform(self, source, stamp):
            """-> (frame, rotation 3x3, translation) taking camera points into the grid frame, or None."""
            if self.frame_used:
                frames = [self.frame_used]
            else:
                # The grid stays in the frame it starts in, so give the map frame time to appear
                # (SLAM starts a few seconds after the camera in a replay) before settling for odom.
                self.first_try = self.first_try or time.monotonic()
                frames = self.frames if time.monotonic() - self.first_try > self.frame_wait else self.frames[:1]
            for frame in frames:
                for when in (Time.from_msg(stamp), Time()):          # at the image's time, else the newest
                    try:
                        if not self.tf.can_transform(frame, source, when):
                            continue
                        t = self.tf.lookup_transform(frame, source, when).transform
                    except Exception:
                        continue
                    q, v = t.rotation, t.translation
                    return frame, quat_to_matrix(q.x, q.y, q.z, q.w), np.array([v.x, v.y, v.z])
            return None

        def on_depth(self, msg):
            now = time.monotonic()
            if self.info is None or now - self.last < self.period:
                return
            self.last = now
            found = self.transform(msg.header.frame_id, msg.header.stamp)
            if found is None:
                self.skipped += 1
                self.once('tf', f'No position for the camera yet (TF {self.frames[0]} or {self.frames[1]} <- '
                                f'{msg.header.frame_id}). Waiting.')
                return
            frame, rot, trans = found
            if self.frame_used is None:
                self.frame_used = frame
                if frame != self.frames[0]:
                    self.once('frame', f'No {self.frames[0]} frame (not mapping): the grid is kept in {frame}, '
                                       'which drifts slowly.')
            try:
                depth = depth_to_metres(msg.data, msg.height, msg.width, msg.step, msg.encoding, bool(msg.is_bigendian))
            except ValueError as e:
                self.once('enc', str(e))
                return
            fx, fy, cx, cy = scaled_intrinsics(self.info.k, self.info.width, self.info.height, msg.width, msg.height)
            if fx <= 0 or fy <= 0:
                return
            pts = depth_to_points(depth, fx, fy, cx, cy, self.step, self.grid.min_range, self.grid.max_range + 2.0)
            in_map = pts.astype(np.float64) @ rot.T + trans
            obstacles = self.grid.update(in_map, trans[:2])
            self.used += 1
            if self.pgrid is not None:
                try:
                    self.profile_step(pts, msg)
                except Exception as e:
                    self.once('profile', f'Slopes and drops layer failed on a picture and is skipped: {e}')
            header = msg.header
            header.frame_id = frame
            self.points_pub.publish(make_cloud(obstacles.astype(np.float32), header))
            near = self.grid.near(trans[:2], self.near_reach)            # the VOTED obstacles round the car, with every picture
            self.near_pub.publish(make_cloud(np.column_stack([near, np.zeros(len(near))]).astype(np.float32), header))

        def profile_step(self, pts, msg):
            """One depth picture -> terrain_profile's fan -> votes on the map."""
            if self.base_cam is None:                        # where the camera sits on the car (fixed)
                if not self.tf.can_transform(self.base_frame, msg.header.frame_id, Time()):
                    return
                t = self.tf.lookup_transform(self.base_frame, msg.header.frame_id, Time()).transform
                q, v = t.rotation, t.translation
                self.base_cam = (quat_to_matrix(q.x, q.y, q.z, q.w), np.array([v.x, v.y, v.z]))
            car = self.transform(self.base_frame, msg.header.stamp)       # where the car is on the map
            if car is None or car[0] != self.frame_used:
                return
            _, rot, trans = car
            in_car = pts.astype(np.float64) @ self.base_cam[0].T + self.base_cam[1]
            out = self.profiler.classify(in_car, getattr(self, 'pitch', 0.0))
            self.pgrid.update(out, trans[0], trans[1], math.atan2(rot[1, 0], rot[0, 0]))

        def publish_one(self, pub, out):
            data, x0, y0 = out
            g = OccupancyGrid()
            g.header.stamp = self.get_clock().now().to_msg()
            g.header.frame_id = self.frame_used or self.frames[0]
            g.info.resolution = self.grid.cell
            g.info.height, g.info.width = data.shape
            g.info.origin.position.x, g.info.origin.position.y = float(x0), float(y0)
            g.info.origin.orientation.w = 1.0
            g.data = data.reshape(-1).tolist()
            pub.publish(g)

        def publish_grid(self):
            if self.pgrid is not None:
                prof = self.pgrid.occupancy()
                if prof is not None:
                    self.publish_one(self.profile_pub, prof)
            out = self.grid.occupancy()
            if out is None:
                return
            data, x0, y0 = out
            g = OccupancyGrid()
            g.header.stamp = self.get_clock().now().to_msg()
            g.header.frame_id = self.frame_used or self.frames[0]
            g.info.resolution = self.grid.cell
            g.info.height, g.info.width = data.shape
            g.info.origin.position.x, g.info.origin.position.y = float(x0), float(y0)
            g.info.origin.orientation.w = 1.0
            g.data = data.reshape(-1).tolist()
            self.grid_pub.publish(g)

        def report(self):
            if self.used == 0 and self.skipped == 0:
                self.once('none', 'No depth images yet. Is the camera running (camera:=true)?')
                return
            self.get_logger().info(f'{self.used} depth frames used so far, {self.grid.obstacle_cells()} obstacle cells.')
            if self.pgrid is not None and self.pgrid.pictures:
                c = self.pgrid.counts()
                self.get_logger().info(
                    f'slopes and drops: {self.pgrid.pictures} pictures; cells flat {c["flat"]}, ramp {c["ramp"]}, '
                    f'step up {c["step"]}, drop {c["drop"]}, ground not seen {c["no_ground"]}')
            if self.grid.outside > 10000:
                self.once('outside', f'The car has left the {self.grid.n * self.grid.cell:.0f} m grid: '
                                     'points beyond it are ignored (size_m in config/fusion.yaml).')

    rclpy.init()
    node = ObstacleGridNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
