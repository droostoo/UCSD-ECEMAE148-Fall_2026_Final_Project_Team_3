#!/usr/bin/env python3
"""
map_pack.py - while mapping, write a small "map pack": everything map_make.py needs, already boiled down,
so the map is built in about a minute without reading the 5 GB recording again.             (new in v51)

    python3 map_pack.py --name plaza3          started by godspeed_map.launch.py, not by godspeed_drive.launch.py

Writes /home/projects/maps/<name>/pack.npz (some tens of MB), once a minute and when it is stopped:
    the LiDAR scans and the car's motion      as scan_export.py does
    each terrain-network picture              -> the ground cells it saw (5 cm, on the car) and their class
    each second depth picture (5 a second)    -> cells with obstacle / ground points, the furthest reading
                                                 per direction, and the ramps / steps / drops fan
The pictures are judged HERE, while driving, with the settings of config/fusion.yaml. They are placed on
the map later, by map_make.py, at the position fitted after the drive. A change to the depth or terrain
settings therefore needs the slow build from the recording (map_make.py <name> --full).

Plain numpy below the line "ROS"; the Packer class is what the tests drive.
"""
import argparse
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import map_core as mc                                   # noqa: E402

CELL = 0.10                                             # m: cells on the car that pictures are counted into
LABEL_CELL = 0.05                                       # m: finer for the terrain cells (half a map cell), so that
                                                        # turning them onto the map loses next to nothing
MAPS = '/home/projects/maps'


def settings(section):
    try:
        import yaml
        with open(os.path.join(HERE, 'config', 'fusion.yaml')) as f:
            return yaml.safe_load(f)[section]['ros__parameters']
    except Exception:
        return {}


def make_layers():
    """The three judges, set up from config/fusion.yaml (shared with map_make.py)."""
    import depth_terrain
    import obstacle_grid
    import terrain_map
    import terrain_profile
    og, tm = settings('obstacle_grid'), settings('terrain_map')
    g = lambda d, k, v: type(v)(d.get(k, v))
    obstacles = obstacle_grid.ObstacleGrid(
        size_m=g(og, 'size_m', 100.0), cell=g(og, 'cell', 0.10), min_range=g(og, 'min_range', 0.35),
        max_range=g(og, 'max_range', 4.0), ground_tol=g(og, 'ground_tol', 0.05), ground_slope=g(og, 'ground_slope', 0.03),
        max_height=g(og, 'max_height', 0.60), drop_depth=g(og, 'drop_depth', 0.15), min_points=g(og, 'min_points', 3),
        hit=g(og, 'hit', 0.7), miss=g(og, 'miss', 0.35), occupied_at=g(og, 'occupied_at', 1.5),
            through_miss=g(og, 'through_miss', 0.35), clear_margin=g(og, 'clear_margin', 0.30))
    profiler = terrain_profile.TerrainProfile(max_range=obstacles.max_range, ground_bias_deg=g(og, 'ground_bias_deg', 0.0))
    profile = depth_terrain.ProfileGrid(size_m=obstacles.n * obstacles.cell, cell=obstacles.cell)
    terrain = terrain_map.TerrainMap(
        size_m=g(tm, 'size_m', 100.0), cell=g(tm, 'cell', 0.10), min_range=g(tm, 'min_range', 0.45),
        max_range=g(tm, 'max_range', 3.5), step=g(tm, 'step', 4), min_votes=g(tm, 'min_votes', 2), max_votes=g(tm, 'max_votes', 60))
    costs = [g(tm, 'cost_road', 0), g(tm, 'cost_sidewalk', 0), g(tm, 'cost_terrain', 60), g(tm, 'cost_vegetation', 100)]
    return dict(obstacles=obstacles, profiler=profiler, profile=profile, terrain=terrain, costs=costs,
                step=g(og, 'decimation', 4))


def count_cells(xy, extra=None, cell=CELL):
    """Points on the car -> (cells int16 (m, 2), how many points in each uint8). extra: a second key per point."""
    if not len(xy):
        return np.zeros((0, 2), np.int16), np.zeros(0, np.uint8)
    ij = np.floor(np.asarray(xy) / cell).astype(np.int64)
    key = (ij[:, 0] + 2048) * 4096 + (ij[:, 1] + 2048)
    if extra is not None:
        key = key * 8 + np.asarray(extra, np.int64)
    u, n = np.unique(key, return_counts=True)
    cells = u // 8 if extra is not None else u
    out = np.column_stack([cells // 4096 - 2048, cells % 4096 - 2048]).astype(np.int16)
    return (out, (u % 8).astype(np.uint8)) if extra is not None else (out, np.minimum(n, 255).astype(np.uint8))


def centres(cells, cell=CELL):
    return (np.asarray(cells, np.float64) + 0.5) * cell


class Packer:
    def __init__(self, depth_every=2):
        L = make_layers()
        self.terrain, self.obstacles, self.profiler, self.step = L['terrain'], L['obstacles'], L['profiler'], L['step']
        self.r_car, self.t_car = mc.camera_on_car()
        self.r_map, self.t_map = mc.camera_on_map(np.zeros(3))          # the camera, with the car at the origin
        self.depth_every, self.depth_seen = max(1, depth_every), 0
        self.t0 = None
        self.scans, self.local, self.map = [], [], []
        self.lab_t, self.lab_n, self.lab_ij, self.lab_layer = [], [], [], []
        self.dep_t, self.obs_n, self.obs_ij, self.obs_c, self.gnd_n, self.gnd_ij, self.gnd_c = [], [], [], [], [], [], []
        self.far, self.prof_label, self.prof_slope = [], [], []
        self.fan = None

    def rel(self, t):
        if self.t0 is None:
            self.t0 = t
        return t - self.t0

    def add_scan(self, t, ranges, angle_min, angle_step):
        r = np.nan_to_num(np.asarray(ranges, np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        self.scans.append((self.rel(t), float(angle_min), float(angle_step), np.clip(np.round(r * 1000.0), 0, 65535).astype(np.uint16)))

    def add_local(self, t, x, y, yaw, v=0.0, wz=0.0):
        self.local.append((self.rel(t), x, y, yaw, v, wz))

    def add_map(self, t, x, y, yaw, v=0.0, wz=0.0):
        self.map.append((self.rel(t), x, y, yaw, v, wz))

    def add_labels(self, t, labels, k):
        xy, layer = self.terrain.project(labels, k, self.r_map, self.t_map)
        cells, lay = count_cells(xy, layer, LABEL_CELL)
        self.lab_t.append(self.rel(t)); self.lab_n.append(len(cells)); self.lab_ij.append(cells); self.lab_layer.append(lay)
        return centres(cells, LABEL_CELL), lay              # (for the live picture of what has been covered)

    def add_depth(self, t, depth_mm, k, pitch=0.0):
        self.depth_seen += 1
        if self.depth_seen % self.depth_every:
            return False
        og = self.obstacles
        pts = mc.depth_points(depth_mm, k[0], k[1], k[2], k[3], self.step, og.min_range, og.max_range + 2.0)
        car = pts @ self.r_car.T + self.t_car
        cam = self.t_car[:2]
        dist, ground, obstacle = og.classify(car, cam)
        oc, on = count_cells(car[obstacle, :2])
        gc, gn = count_cells(car[ground, :2])
        valid = np.isfinite(dist) & (dist >= og.min_range)
        import obstacle_grid
        far = obstacle_grid.far_by_bearing(np.arctan2(car[valid, 1] - cam[1], car[valid, 0] - cam[0]), dist[valid]) \
            if valid.any() else np.zeros(180, np.float32)
        out = self.profiler.classify(car, pitch)
        if self.fan is None:
            self.fan = (out['x'].astype(np.float32), out['y'].astype(np.float32))
        self.dep_t.append(self.rel(t))
        self.obs_n.append(len(oc)); self.obs_ij.append(oc); self.obs_c.append(on)
        self.gnd_n.append(len(gc)); self.gnd_ij.append(gc); self.gnd_c.append(gn)
        self.far.append(far.astype(np.float16))
        self.prof_label.append(out['label'].astype(np.uint8))
        self.prof_slope.append(np.clip(np.round(np.nan_to_num(out['slope_deg'])), -127, 127).astype(np.int8))
        return True

    def arrays(self):
        width = max((len(s[3]) for s in self.scans), default=0)
        mm = np.zeros((len(self.scans), width), np.uint16)
        for i, s in enumerate(self.scans):
            mm[i, :len(s[3])] = s[3]
        cat = lambda parts, shape, dt: np.concatenate(parts) if parts else np.zeros(shape, dt)
        rows = lambda r: np.array(r, np.float64) if r else np.zeros((0, 0))
        return dict(
            pack_version=1, cell=CELL, label_cell=LABEL_CELL, time0=np.float64(self.t0 or 0.0),
            scan_t=np.array([s[0] for s in self.scans]), scan_angle_min=np.array([s[1] for s in self.scans], np.float32),
            scan_angle_step=np.array([s[2] for s in self.scans], np.float32), scan_mm=mm, raw_t=np.zeros(0),
            local=rows(self.local), map=rows(self.map),
            lab_t=np.array(self.lab_t), lab_n=np.array(self.lab_n, np.int32),
            lab_ij=cat(self.lab_ij, (0, 2), np.int16), lab_layer=cat(self.lab_layer, (0,), np.uint8),
            dep_t=np.array(self.dep_t), obs_n=np.array(self.obs_n, np.int32), obs_ij=cat(self.obs_ij, (0, 2), np.int16),
            obs_c=cat(self.obs_c, (0,), np.uint8), gnd_n=np.array(self.gnd_n, np.int32),
            gnd_ij=cat(self.gnd_ij, (0, 2), np.int16), gnd_c=cat(self.gnd_c, (0,), np.uint8),
            far=np.array(self.far, np.float16).reshape(len(self.far), 180),
            prof_label=np.array(self.prof_label, np.uint8), prof_slope=np.array(self.prof_slope, np.int8),
            fan_x=self.fan[0] if self.fan else np.zeros((0, 0), np.float32),
            fan_y=self.fan[1] if self.fan else np.zeros((0, 0), np.float32))

    def save(self, path):
        """Written whole to a second file and then swapped in, so a pack on disk is never half written."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + '.part.npz'
        np.savez(tmp, **self.arrays())
        os.replace(tmp, path)
        return os.path.getsize(path)


def frames(pack):
    """A loaded pack -> ('pack_labels' | 'pack_depth', seconds, payload) in order of time, for map_make.py."""
    lab_at = np.concatenate([[0], np.cumsum(pack['lab_n'])])
    obs_at = np.concatenate([[0], np.cumsum(pack['obs_n'])])
    gnd_at = np.concatenate([[0], np.cumsum(pack['gnd_n'])])
    fan = dict(x=pack['fan_x'], y=pack['fan_y'])
    events = [(float(t), 0, i) for i, t in enumerate(pack['lab_t'])] + [(float(t), 1, i) for i, t in enumerate(pack['dep_t'])]
    for t, kind, i in sorted(events):
        if kind == 0:
            s = slice(lab_at[i], lab_at[i + 1])
            yield 'pack_labels', t, (centres(pack['lab_ij'][s], float(pack['label_cell'])), pack['lab_layer'][s])
        else:
            o, g = slice(obs_at[i], obs_at[i + 1]), slice(gnd_at[i], gnd_at[i + 1])
            yield 'pack_depth', t, dict(obs_xy=centres(pack['obs_ij'][o]), obs_n=pack['obs_c'][o],
                                        gnd_xy=centres(pack['gnd_ij'][g]), gnd_n=pack['gnd_c'][g],
                                        far=pack['far'][i].astype(np.float32),
                                        fan=dict(fan, label=pack['prof_label'][i], slope_deg=pack['prof_slope'][i].astype(np.float32)))


# ------------------------------------------------------------------------------------------------ ROS
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--name', required=True)
    ap.add_argument('--dir', default=MAPS)
    ap.add_argument('--save-every', type=float, default=60.0)
    ap.add_argument('--show-every', type=float, default=3.0, help='s between pictures of what has been covered')
    a, _ = ap.parse_known_args()
    path = os.path.join(a.dir, a.name, 'pack.npz')

    import rclpy
    from nav_msgs.msg import OccupancyGrid, Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.serialization import deserialize_message
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, Image, LaserScan
    from tf2_ros import Buffer, TransformListener

    def picture(m, dtype):
        """An Image message as an array, without copying it."""
        dt = np.dtype(dtype)
        return np.frombuffer(m.data, dt).reshape(m.height, m.step // dt.itemsize)[:, :m.width]

    def depth_as_mm(m):
        enc = m.encoding.lower()
        if enc in ('16uc1', 'mono16'):
            return picture(m, '>u2' if m.is_bigendian else '<u2')
        a = picture(m, '>f4' if m.is_bigendian else '<f4')                       # 32FC1, metres
        return np.clip(np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0) * 1000.0, 0, 65535).astype(np.uint16)

    stamp = lambda m: m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
    yaw_of = lambda q: math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

    def scaled(info, width, height):
        fx, fy, cx, cy = info.k[0], info.k[4], info.k[2], info.k[5]
        if info.width and info.height and (info.width != width or info.height != height):
            sx, sy = width / info.width, height / info.height
            fx, cx, fy, cy = fx * sx, cx * sx, fy * sy, cy * sy
        return fx, fy, cx, cy

    class MapPack(Node):
        def __init__(self):
            super().__init__('map_pack')
            self.pack = Packer()
            self.info = {}
            self.slowest = 0.0
            self.failed = set()
            for topic, key in (('/oak/stereo/camera_info', 'depth'), ('/terrain/camera_info', 'labels')):
                self.create_subscription(CameraInfo, topic, lambda m, k=key: self.info.__setitem__(k, m), qos_profile_sensor_data)
            self.create_subscription(LaserScan, '/scan_filtered', self.guard('scan', lambda m: self.pack.add_scan(
                stamp(m), m.ranges, m.angle_min, m.angle_increment)), qos_profile_sensor_data)
            for topic, add in (('/odometry/local', self.pack.add_local), ('/odometry/map', self.pack.add_map)):
                self.create_subscription(Odometry, topic, self.guard(topic, lambda m, add=add: add(
                    stamp(m), m.pose.pose.position.x, m.pose.pose.position.y, yaw_of(m.pose.pose.orientation),
                    m.twist.twist.linear.x, m.twist.twist.angular.z)), 50)
            # The pictures arrive still packed (raw=True) and only those that are used get unpacked: unpacking
            # all 10 depth pictures a second in Python is what overloaded the Pi on 8 Dec (v52).
            self.create_subscription(Image, '/terrain/labels', self.guard('labels', self.on_labels), qos_profile_sensor_data, raw=True)
            self.create_subscription(Image, '/oak/stereo/image_raw', self.guard('depth', self.on_depth), qos_profile_sensor_data, raw=True)
            self.pitch = 0.0                                 # the car's nose-up tilt, for judging ramps against level
            try:
                from std_msgs.msg import Float32
                self.create_subscription(Float32, '/car/pitch_deg', lambda m: setattr(self, 'pitch', math.radians(m.data)), 10)
            except Exception:
                pass
            self.create_timer(a.save_every, self.save)
            # What has been covered, to look at while driving: the terrain cells placed with the car's live
            # position -> /terrain/grid (the launch leaves terrain_map.py out in mapping mode; this replaces it).
            self.live = make_layers()
            self.tf = Buffer()
            self.listener = TransformListener(self.tf, self)
            self.grid_pub = self.create_publisher(OccupancyGrid, '/terrain/grid', 2)
            self.create_timer(a.show_every, self.guard('coverage', lambda _=None: self.show()))
            self.get_logger().info('Map pack: writing %s once a minute and at the end.' % path)

        def guard(self, what, fn):
            def run(msg=None):
                t0 = time.monotonic()
                try:
                    fn(msg)
                except Exception as e:                       # one bad message must not end the pack
                    if what not in self.failed:
                        self.failed.add(what)
                        self.get_logger().error('Map pack: a %s message could not be packed (%s). Carrying on; '
                                                'the full recording still has it.' % (what, e))
                self.slowest = max(self.slowest, time.monotonic() - t0)
            return run

        def on_labels(self, raw):
            if 'labels' not in self.info:
                return
            m = deserialize_message(raw, Image)
            xy, layer = self.pack.add_labels(stamp(m), picture(m, np.uint8), scaled(self.info['labels'], m.width, m.height))
            pose = self.car_on_map()
            if pose is not None and len(xy):
                c, s = math.cos(pose[2]), math.sin(pose[2])
                on_map = np.column_stack([pose[0] + c * xy[:, 0] - s * xy[:, 1], pose[1] + s * xy[:, 0] + c * xy[:, 1]])
                self.live['terrain'].vote(on_map, layer, pose)

        def on_depth(self, raw):
            if 'depth' not in self.info:
                return
            if (self.pack.depth_seen + 1) % self.pack.depth_every:
                self.pack.depth_seen += 1                    # skipped pictures are not even unpacked
                return
            m = deserialize_message(raw, Image)
            self.pack.add_depth(stamp(m), depth_as_mm(m), scaled(self.info['depth'], m.width, m.height), self.pitch)

        def car_on_map(self):
            """Where localizer2 says the car is now (x, y, heading), or None."""
            try:
                if not self.tf.can_transform('map', 'base_link', Time()):
                    return None
                t = self.tf.lookup_transform('map', 'base_link', Time()).transform
                return np.array([t.translation.x, t.translation.y, yaw_of(t.rotation)])
            except Exception:
                return None

        def show(self):
            got = self.live['terrain'].occupancy(self.live['costs'])
            if got is None:
                return
            data, x0, y0 = got
            g = OccupancyGrid()
            g.header.stamp = self.get_clock().now().to_msg()
            g.header.frame_id = 'map'
            g.info.resolution = float(self.live['terrain'].cell)
            g.info.height, g.info.width = data.shape
            g.info.origin.position.x, g.info.origin.position.y = float(x0), float(y0)
            g.info.origin.orientation.w = 1.0
            g.data = np.ascontiguousarray(data, np.int8).reshape(-1).tolist()
            self.grid_pub.publish(g)

        def save(self):
            p = self.pack
            if not p.scans:
                self.get_logger().warn('Map pack: no LiDAR scans yet, nothing written.')
                return
            t0 = time.monotonic()
            size = p.save(path)
            self.get_logger().info('Map pack: %d scans, %d depth and %d terrain pictures, %.1f MB (written in %.1f s; '
                                   'slowest message %.2f s).' % (len(p.scans), len(p.dep_t), len(p.lab_t), size / 1e6,
                                                                 time.monotonic() - t0, self.slowest))

    rclpy.init()
    node = MapPack()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.save()
            print('MAP PACK SAVED: %s' % path, flush=True)
        except Exception as e:
            print('MAP PACK NOT SAVED at the end (%s). The last one written during the drive is kept.' % e, flush=True)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
