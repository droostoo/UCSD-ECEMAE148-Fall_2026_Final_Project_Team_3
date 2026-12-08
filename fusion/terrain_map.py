#!/usr/bin/env python3
"""
terrain_map.py - paint the terrain network's classes onto the map.              (new in v41)

    /terrain/labels (a class per pixel) + where the camera is (TF)  ->  this node
    --> /terrain/map_points   coloured points, one per 10 cm cell of ground: the layer to switch
                              on in Foxglove's 3D panel (colour mode RGB)
    --> /terrain/grid         the same as a map layer with a cost per cell (for the navigator):
                              road and sidewalk 0, terrain (grass, dirt) 60, vegetation 100,
                              not seen -1

Started by godspeed.launch.py with camera:=true terrain:=true (terrain_map:=false leaves it out).
It only publishes: nothing reads these yet.

How it works. The camera's height and tilt on the car are known (calibrated), so every pixel is a
known line of sight, and where that line meets the ground is where that pixel's class belongs.
Three rules keep it honest:
  - Only ground is painted: road, sidewalk and terrain. In each column of the picture, from the
    bottom up, painting stops at the first thing that is not ground (a wall, a person, a bush),
    because what is behind it cannot be placed. A bush gets one cell where it meets the ground.
  - Only out to max_range (3.5 m). The camera is 26 cm off the ground, so far ground is seen at a
    very flat angle: at 3 m, one degree of nose-dip moves a pixel 0.6 m along the ground.
  - A cell takes the class most pictures agreed on, and needs min_votes pictures before it shows.

Not handled yet: slopes (the ground is taken as flat and level with the car), and the car's own
pitch while braking. People and cars are left out: they move.
"""
import numpy as np

# Cityscapes class numbers as /terrain/labels carries them -> layer number here
ROAD, SIDEWALK, TERRAIN, VEGETATION = 1, 2, 3, 4
LAYER_OF = {0: ROAD, 1: SIDEWALK, 9: TERRAIN, 8: VEGETATION}
GROUND_CLASSES = (0, 1, 9)
NAMES = ['not seen', 'road', 'sidewalk', 'terrain', 'vegetation']
COLOURS = np.array([[0, 0, 0], [128, 64, 128], [244, 35, 232], [160, 100, 40], [0, 200, 0]], np.uint8)   # as the overlay


class TerrainMap:
    def __init__(self, size_m=100.0, cell=0.10, min_range=0.45, max_range=3.5, step=4, min_votes=2,
                 max_votes=60, ground_z=0.0):
        self.cell, self.n = float(cell), int(round(size_m / cell))
        self.min_range, self.max_range, self.step = float(min_range), float(max_range), max(1, int(step))
        self.min_votes, self.max_votes, self.ground_z = int(min_votes), int(max_votes), float(ground_z)
        self.votes = np.zeros((5, self.n, self.n), np.uint8)
        self.best = np.zeros((self.n, self.n), np.uint8)
        self.origin = None                                 # x, y of the grid's corner
        self.outside = 0
        self._rays = (None, None)

    def rays(self, shape, k):
        """Lines of sight of the pixels used, in the camera's picture frame (x right, y down, z forward)."""
        key = (tuple(shape), tuple(round(float(v), 3) for v in k))
        if self._rays[0] != key:
            h, w = shape
            fx, fy, cx, cy = [float(v) for v in k]
            v = np.arange(self.step // 2, h, self.step)
            u = np.arange(self.step // 2, w, self.step)
            uu, vv = np.meshgrid(u, v)
            d = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu, float)], axis=-1)
            self._rays = (key, (v, u, d))
        return self._rays[1]

    def project(self, labels, k, rot, trans):
        """-> (x, y of ground points in the map frame (m, 2), layer number of each (m,))."""
        v, u, d = self.rays(labels.shape, k)
        lab = labels[np.ix_(v, u)]                          # rows: top of the picture first
        ground = np.isin(lab, GROUND_CLASSES)
        clear = np.cumprod(ground[::-1], axis=0).astype(bool)[::-1]     # ground all the way down to the bottom edge
        layer = np.zeros(lab.shape, np.uint8)
        for cls in GROUND_CLASSES:
            layer[clear & (lab == cls)] = LAYER_OF[cls]
        first = len(v) - 1 - clear.sum(axis=0)              # row of the first thing that is not ground, per column
        cols = np.flatnonzero(first >= 0)
        bush = cols[lab[first[cols], cols] == 8]
        layer[first[bush], bush] = VEGETATION               # a bush: one cell, where it meets the ground
        dm = d @ np.asarray(rot, float).T                   # the same lines of sight in the map frame
        down = dm[..., 2]
        use = (layer > 0) & (down < -0.05)                  # looking at least 3 degrees below level
        s = (self.ground_z - float(trans[2])) / np.where(use, down, -1.0)
        x = float(trans[0]) + s * dm[..., 0]
        y = float(trans[1]) + s * dm[..., 1]
        r = np.hypot(x - trans[0], y - trans[1])
        use &= (r >= self.min_range) & (r <= self.max_range)
        return np.column_stack([x[use], y[use]]), layer[use]

    def update(self, labels, k, rot, trans):
        """One labels picture. -> how many cells it voted on."""
        xy, layer = self.project(labels, k, rot, trans)
        return self.vote(xy, layer, trans)

    def vote(self, xy, layer, trans):
        """Ground points of one picture on the map (x, y) with their layer numbers -> how many cells it voted on.
        trans: where the camera (or the car) is; only used to centre the grid on the first picture."""
        if self.origin is None:
            half = self.n * self.cell / 2.0
            self.origin = np.floor(np.array([trans[0] - half, trans[1] - half]) / self.cell) * self.cell
        if not len(xy):
            return 0
        ij = np.floor((xy - self.origin) / self.cell).astype(np.int64)
        inside = (ij[:, 0] >= 0) & (ij[:, 0] < self.n) & (ij[:, 1] >= 0) & (ij[:, 1] < self.n)
        self.outside += int((~inside).sum())
        ij, layer = ij[inside], layer[inside].astype(np.int64)
        cellid = ij[:, 0] * self.n + ij[:, 1]
        keys = np.unique(layer * self.n * self.n + cellid)  # one vote per picture for a class in a cell
        flat = self.votes.reshape(-1)
        flat[keys] = np.minimum(flat[keys].astype(np.int32) + 1, 255)
        cells = np.unique(cellid)
        ix, iy = cells // self.n, cells % self.n
        v = self.votes[:, ix, iy]
        full = v.max(axis=0) >= self.max_votes              # keep it able to change its mind
        if full.any():
            self.votes[:, ix[full], iy[full]] = v[:, full] // 2
            v = self.votes[:, ix, iy]
        top = v[1:].argmax(axis=0) + 1
        self.best[ix, iy] = np.where(v[1:].max(axis=0) >= self.min_votes, top, 0)
        return len(cells)

    def cells(self):
        """-> (x, y of the centre of every painted cell (m, 2), layer number (m,))."""
        if self.origin is None:
            return np.zeros((0, 2)), np.zeros(0, np.uint8)
        ix, iy = np.nonzero(self.best)
        return np.column_stack([ix, iy]) * self.cell + self.origin + self.cell / 2.0, self.best[ix, iy]

    def occupancy(self, costs):
        """-> (cost per cell as rows of y, x of the corner, y of the corner), cut down to the painted part; or None."""
        ix, iy = np.nonzero(self.best)
        if not len(ix):
            return None
        x0, x1, y0, y1 = ix.min(), ix.max() + 1, iy.min(), iy.max() + 1
        table = np.array([-1] + [int(c) for c in costs], np.int8)
        return table[self.best[x0:x1, y0:y1]].T, self.origin[0] + x0 * self.cell, self.origin[1] + y0 * self.cell

    def counts(self):
        return {NAMES[i]: int((self.best == i).sum()) for i in range(1, 5)}


def quat_to_matrix(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def cloud_bytes(xy, layer, z):
    """x, y, z and a colour per point, packed the usual way for a coloured point cloud."""
    out = np.zeros(len(xy), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('rgb', '<u4')])
    out['x'], out['y'], out['z'] = xy[:, 0], xy[:, 1], z
    c = COLOURS[layer].astype(np.uint32)
    out['rgb'] = (c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]
    return out.tobytes()


def main():
    import array
    import time

    import rclpy
    from nav_msgs.msg import OccupancyGrid
    from rclpy.node import Node
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
    from tf2_ros import Buffer, TransformListener

    class TerrainMapNode(Node):
        def __init__(self):
            super().__init__('terrain_map')
            p = self.declare_parameter
            self.frames = [p('map_frame', 'map').value, p('fallback_frame', 'odom').value]
            self.map = TerrainMap(size_m=float(p('size_m', 100.0).value), cell=float(p('cell', 0.10).value),
                                  min_range=float(p('min_range', 0.45).value), max_range=float(p('max_range', 3.5).value),
                                  step=int(p('pixel_step', 4).value), min_votes=int(p('min_votes', 2).value))
            self.costs = [int(p('cost_road', 0).value), int(p('cost_sidewalk', 0).value),
                          int(p('cost_terrain', 60).value), int(p('cost_vegetation', 100).value)]
            self.z = float(p('draw_height', 0.03).value)
            self.info, self.frame_used, self.told = None, None, set()
            self.first_try, self.frame_wait = None, float(p('frame_wait_s', 15.0).value)
            self.used = self.skipped = self.late = 0
            self.tf = Buffer()
            self.listener = TransformListener(self.tf, self)
            self.points_pub = self.create_publisher(PointCloud2, '/terrain/map_points', 2)
            self.grid_pub = self.create_publisher(OccupancyGrid, '/terrain/grid', 2)
            self.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                           for i, n in enumerate(('x', 'y', 'z', 'rgb'))]
            self.create_subscription(CameraInfo, '/terrain/camera_info', lambda m: setattr(self, 'info', m), 2)
            self.create_subscription(Image, '/terrain/labels', self.on_labels, 2)
            self.create_timer(1.0, self.publish)
            self.create_timer(20.0, self.report)
            self.get_logger().info(
                'Terrain classes are painted onto the map: %.0f cm cells, ground from %.1f to %.1f m ahead. '
                'In Foxglove: /terrain/map_points in the 3D panel, colour mode RGB.'
                % (self.map.cell * 100, self.map.min_range, self.map.max_range))

        def once(self, key, text):
            if key not in self.told:
                self.told.add(key)
                self.get_logger().warn(text)

        def transform(self, source, stamp):
            """-> (frame, rotation, translation, at the picture's own time?) or None."""
            if self.frame_used:
                frames = [self.frame_used]
            else:
                # The layer stays in the frame it starts in, so give the map frame time to appear
                # (SLAM starts a few seconds after the camera in a replay) before settling for odom.
                self.first_try = self.first_try or time.monotonic()
                frames = self.frames if time.monotonic() - self.first_try > self.frame_wait else self.frames[:1]
            for frame in frames:
                for exact, when in ((True, Time.from_msg(stamp)), (False, Time())):
                    try:
                        if not self.tf.can_transform(frame, source, when):
                            continue
                        t = self.tf.lookup_transform(frame, source, when).transform
                    except Exception:
                        continue
                    q, v = t.rotation, t.translation
                    return frame, quat_to_matrix(q.x, q.y, q.z, q.w), np.array([v.x, v.y, v.z]), exact
            return None

        def on_labels(self, msg):
            if self.info is None or msg.encoding != 'mono8':
                return
            found = self.transform(msg.header.frame_id, msg.header.stamp)
            if found is None:
                self.skipped += 1
                self.once('tf', 'No position for the camera yet (TF %s or %s <- %s). Waiting.'
                          % (self.frames[0], self.frames[1], msg.header.frame_id))
                return
            frame, rot, trans, exact = found
            if self.frame_used is None:
                self.frame_used = frame
                if frame != self.frames[0]:
                    self.once('frame', 'No %s frame (localizer 2 not running): the terrain layer is kept in %s, '
                                       'which drifts slowly.' % (self.frames[0], frame))
            self.late += 0 if exact else 1
            labels = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width]
            k = self.info.k
            self.map.update(labels, (k[0], k[4], k[2], k[5]), rot, trans)
            self.used += 1

        def publish(self):
            xy, layer = self.map.cells()
            if not len(xy):
                return
            stamp = self.get_clock().now().to_msg()
            frame = self.frame_used or self.frames[0]
            c = PointCloud2()
            c.header.stamp, c.header.frame_id = stamp, frame
            c.height, c.width, c.fields = 1, int(len(xy)), self.fields
            c.is_bigendian, c.point_step, c.row_step, c.is_dense = False, 16, 16 * int(len(xy)), True
            c.data = array.array('B', cloud_bytes(xy, layer, self.z))
            self.points_pub.publish(c)
            data, x0, y0 = self.map.occupancy(self.costs)
            g = OccupancyGrid()
            g.header.stamp, g.header.frame_id = stamp, frame
            g.info.resolution = self.map.cell
            g.info.height, g.info.width = data.shape
            g.info.origin.position.x, g.info.origin.position.y = float(x0), float(y0)
            g.info.origin.orientation.w = 1.0
            g.data = array.array('b', np.ascontiguousarray(data).tobytes())
            self.grid_pub.publish(g)

        def report(self):
            if self.used == 0:
                if self.skipped == 0:
                    self.once('none', 'No terrain labels yet. Is the camera running with terrain:=true?')
                return
            n = self.map.counts()
            self.get_logger().info('%d label pictures used; painted cells: %s.'
                                   % (self.used, ', '.join('%s %d' % (k, v) for k, v in n.items())))
            if self.late > 0.5 * self.used and self.used > 20:
                self.once('late', 'Most pictures were placed with the car\'s newest position, not the position at '
                                  'the moment they were taken: the layer smears while driving.')
            if self.map.outside > 10000:
                self.once('outside', 'The car has left the %.0f m terrain grid: ground beyond it is not painted '
                                     '(size_m in config/fusion.yaml).' % (self.map.n * self.map.cell))

    rclpy.init()
    node = TerrainMapNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
