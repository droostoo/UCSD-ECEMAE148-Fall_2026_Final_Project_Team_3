#!/usr/bin/env python3
"""
map_save.py - save the map the car has built so far, with its layers, to a folder.   (new in v41)

    python3 map_save.py <name>            while the launch is running (localizer2:=true)
    python3 map_save.py <name> --dir /somewhere/else

Writes /home/projects/maps/<name>/ (outside the git repo: maps are data, not code):
    lidar.pgm + lidar.yaml   the LiDAR map in the standard ROS map format (what Nav2's map server
                             loads): white free, black wall, grey not seen
    layers.npz               every layer exactly as recorded, for programs: the LiDAR map, the
                             terrain classes (0 not seen, 1 road, 2 sidewalk, 3 terrain, 4 vegetation),
                             a combined cost (0 free ... 100 blocked, -1 not seen), cell size, corner
    picture.png              to look at: the LiDAR map with the terrain classes in their colours
    info.txt                 sizes and what was seen

Layers saved: LiDAR (/map) always; terrain (/terrain/grid) if the launch runs with terrain:=true.
map_play.py <name> puts a saved map back on /map and /terrain/grid with no car running, so a
route planner can be tried on it.

The combined cost: a wall in the LiDAR map is 100. Free floor takes the terrain layer's cost where
terrain was seen (road, sidewalk 0; grass or dirt 60; vegetation 100), else 0. Not seen stays -1.
"""
import argparse
import os
import sys
import time

import numpy as np

DEFAULT_DIR = '/home/projects/maps'
TERRAIN_COLOURS = {0: (128, 64, 128), 60: (160, 100, 40), 100: (0, 200, 0)}      # by cost, as the overlay (RGB)


def to_pgm(grid):
    """Occupancy rows (row 0 = lowest y; -1 unknown, 0 free, 100 occupied) -> PGM bytes (row 0 = top)."""
    g = np.asarray(grid, np.int16)
    img = np.full(g.shape, 205, np.uint8)
    img[(g >= 0) & (g < 25)] = 254
    img[g >= 65] = 0
    img = np.flipud(img)
    return b'P5\n%d %d\n255\n' % (img.shape[1], img.shape[0]) + img.tobytes()


def map_yaml(image, resolution, x0, y0):
    return ('image: %s\nmode: trinary\nresolution: %.4f\norigin: [%.4f, %.4f, 0.0]\n'
            'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n' % (image, resolution, x0, y0))


def onto(target_shape, target_res, target_x0, target_y0, layer, res, x0, y0, fill):
    """A layer on its own grid, put onto another grid (nearest cell)."""
    h, w = target_shape
    out = np.full((h, w), fill, np.int16)
    if layer is None:
        return out
    ys = np.floor((target_y0 + (np.arange(h) + 0.5) * target_res - y0) / res).astype(int)
    xs = np.floor((target_x0 + (np.arange(w) + 0.5) * target_res - x0) / res).astype(int)
    oky, okx = (ys >= 0) & (ys < layer.shape[0]), (xs >= 0) & (xs < layer.shape[1])
    out[np.ix_(oky, okx)] = layer[np.ix_(ys[oky], xs[okx])]
    return out


def combine(lidar, terrain_cost):
    """LiDAR map and terrain cost on the same grid -> one cost layer."""
    cost = np.full(lidar.shape, -1, np.int16)
    free = (lidar >= 0) & (lidar < 25)
    cost[free] = 0
    seen = free & (terrain_cost >= 0)
    cost[seen] = terrain_cost[seen]
    cost[lidar >= 65] = 100
    between = (lidar >= 25) & (lidar < 65)
    cost[between] = lidar[between]
    return cost


def picture(lidar, terrain_cost, scale=4):
    """-> RGB image (row 0 = top) of the LiDAR map with the terrain colours on the floor."""
    grey = np.full(lidar.shape, 205, np.uint8)
    grey[(lidar >= 0) & (lidar < 25)] = 254
    grey[lidar >= 65] = 0
    img = np.stack([grey] * 3, axis=-1)
    for cost, colour in TERRAIN_COLOURS.items():
        m = (terrain_cost == cost) & (lidar < 65)
        img[m] = (0.35 * img[m] + 0.65 * np.array(colour)).astype(np.uint8)
    img = np.flipud(img)
    return np.kron(img, np.ones((scale, scale, 1), np.uint8)) if scale > 1 else img


def write(folder, lidar, res, x0, y0, terrain=None, terrain_res=0.1, terrain_x0=0.0, terrain_y0=0.0, scale=4):
    """Write every file. lidar, terrain: occupancy rows (row 0 = lowest y). -> list of lines for info.txt."""
    os.makedirs(folder, exist_ok=True)
    lidar = np.asarray(lidar, np.int16)
    t_cost = onto(lidar.shape, res, x0, y0, None if terrain is None else np.asarray(terrain, np.int16),
                  terrain_res, terrain_x0, terrain_y0, -1)
    cost = combine(lidar, t_cost)
    with open(os.path.join(folder, 'lidar.pgm'), 'wb') as f:
        f.write(to_pgm(lidar))
    with open(os.path.join(folder, 'lidar.yaml'), 'w') as f:
        f.write(map_yaml('lidar.pgm', res, x0, y0))
    classes = np.zeros(lidar.shape, np.uint8)
    for cls, c in ((1, 0), (3, 60), (4, 100)):             # road and sidewalk share cost 0: saved as 1
        classes[t_cost == c] = cls
    np.savez_compressed(os.path.join(folder, 'layers.npz'), lidar=lidar.astype(np.int8), terrain_cost=t_cost.astype(np.int8),
                        terrain_class=classes, cost=cost.astype(np.int8), resolution=res, origin=np.array([x0, y0]),
                        terrain_raw=np.zeros((0, 0), np.int8) if terrain is None else np.asarray(terrain, np.int8),
                        terrain_resolution=terrain_res, terrain_origin=np.array([terrain_x0, terrain_y0]))
    try:
        import cv2
        cv2.imwrite(os.path.join(folder, 'picture.png'), picture(lidar, t_cost, scale)[:, :, ::-1])
        pic = 'picture.png'
    except Exception as e:
        pic = 'no picture (%s)' % e
    h, w = lidar.shape
    free, wall = int(((lidar >= 0) & (lidar < 25)).sum()), int((lidar >= 65).sum())
    lines = ['saved %s' % time.strftime('%Y-%m-%d %H:%M'),
             'LiDAR map: %.1f m x %.1f m (%d x %d cells of %.0f cm), corner at x %.2f, y %.2f m'
             % (w * res, h * res, w, h, res * 100, x0, y0),
             'free floor %.0f m2, walls %d cells' % (free * res * res, wall)]
    if terrain is None:
        lines.append('terrain layer: NOT SAVED (no /terrain/grid: launch with camera:=true terrain:=true)')
    else:
        a = res * res
        lines.append('terrain layer: road or sidewalk %.0f m2, grass or dirt %.0f m2, vegetation %.1f m2'
                     % ((t_cost == 0).sum() * a, (t_cost == 60).sum() * a, (t_cost == 100).sum() * a))
    lines.append('files: lidar.pgm, lidar.yaml, layers.npz, ' + pic)
    with open(os.path.join(folder, 'info.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return lines


def load(folder):
    """-> dict of the arrays in layers.npz (rows: row 0 = lowest y)."""
    d = np.load(os.path.join(folder, 'layers.npz'))
    return {k: d[k] for k in d.files}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('name')
    ap.add_argument('--dir', default=DEFAULT_DIR)
    ap.add_argument('--wait', type=float, default=15.0)
    a = ap.parse_args()
    if not a.name.replace('_', '').replace('-', '').isalnum():
        sys.exit('The name may hold letters, digits, - and _ only.')
    folder = os.path.join(a.dir, a.name)

    import rclpy
    from nav_msgs.msg import OccupancyGrid
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

    rclpy.init()
    node = Node('map_save')
    got = {}
    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(OccupancyGrid, '/map', lambda m: got.__setitem__('map', m), latched)
    node.create_subscription(OccupancyGrid, '/terrain/grid', lambda m: got.__setitem__('terrain', m), 2)
    print('Waiting up to %.0f s for /map (and /terrain/grid) ...' % a.wait)
    t0 = time.time()
    while time.time() - t0 < a.wait and not ('map' in got and ('terrain' in got or time.time() - t0 > 4.0)):
        rclpy.spin_once(node, timeout_sec=0.5)
    node.destroy_node()
    rclpy.shutdown()
    if 'map' not in got:
        sys.exit('No /map received. Is the launch running with localizer2:=true?')
    grid = lambda m: np.array(m.data, np.int16).reshape(m.info.height, m.info.width)
    m, t = got['map'], got.get('terrain')
    extra = {}
    if t is not None:
        if t.header.frame_id != m.header.frame_id:
            print('LOOK: the terrain layer is in frame %s, the map in %s: they will not line up.'
                  % (t.header.frame_id, m.header.frame_id))
        extra = dict(terrain=grid(t), terrain_res=t.info.resolution, terrain_x0=t.info.origin.position.x,
                     terrain_y0=t.info.origin.position.y)
    lines = write(folder, grid(m), m.info.resolution, m.info.origin.position.x, m.info.origin.position.y, **extra)
    print('\n'.join(lines))
    print('Saved in %s' % folder)


if __name__ == '__main__':
    main()
