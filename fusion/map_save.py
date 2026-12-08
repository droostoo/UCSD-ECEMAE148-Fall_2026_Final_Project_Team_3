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

Layers saved: LiDAR (/map) always; terrain (/terrain/grid) if the launch runs with terrain:=true;
depth obstacles (/camera/obstacle_grid: things the depth camera saw standing on the ground, up to
0.6 m high, which the LiDAR at 14.5 cm can miss) if it runs with camera_grid:=true.
map_play.py <name> puts a saved map back on /map and /terrain/grid with no car running, so a
route planner can be tried on it.

The combined cost: a wall in the LiDAR map is 100. Free floor takes the terrain layer's cost where
terrain was seen (road, sidewalk 0; grass or dirt 60; vegetation 100), else 0. A depth obstacle is
100 wherever the LiDAR map is not a wall already. Not seen stays -1.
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


def cost_pgm(cost):
    """The combined cost (-1 unknown, 0..100) -> PGM bytes for Nav2's map_server in mode `raw`: each pixel IS
    the cell's value, 0 free to 100 blocked, and 255 where nothing is known."""
    c = np.asarray(cost, np.int16)
    img = np.where((c >= 0) & (c <= 100), c, 255).astype(np.uint8)
    img = np.flipud(img)
    return b'P5\n%d %d\n255\n' % (img.shape[1], img.shape[0]) + img.tobytes()


def cost_yaml(image, resolution, x0, y0):
    return ('image: %s\nmode: raw\nresolution: %.4f\norigin: [%.4f, %.4f, 0.0]\n'
            'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n' % (image, resolution, x0, y0))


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


def combine(lidar, terrain_cost, depth=None, profile=None):
    """LiDAR map, terrain cost, depth obstacles and the depth camera's slopes and drops on the same
    grid -> one cost layer. Blocked always wins. From the profile layer (depth_terrain.py): steps,
    stairs and drops block (100); a ramp costs 20 to 60 by its slope; "ground not seen" (80) is NOT
    put in the cost: it is kept in its own layer until it has been checked against real pictures."""
    cost = np.full(lidar.shape, -1, np.int16)
    free = (lidar >= 0) & (lidar < 25)
    cost[free] = 0
    seen = free & (terrain_cost >= 0)
    cost[seen] = terrain_cost[seen]
    cost[lidar >= 65] = 100
    between = (lidar >= 25) & (lidar < 65)
    cost[between] = lidar[between]
    if profile is not None:
        ramp = (profile >= 20) & (profile <= 60) & (cost >= 0) & (cost < profile)
        cost[ramp] = profile[ramp]
        cost[(profile >= 99) & (lidar >= 0)] = 100
    if depth is not None:
        cost[(depth >= 50) & (lidar >= 0)] = 100
    return cost


PROFILE_COLOURS = ((20, 60, (40, 110, 255)), (80, 80, (255, 165, 0)), (99, 99, (120, 0, 0)), (100, 100, (230, 0, 230)))
# ramp blue, ground not seen orange, step or stairs up dark red, drop or stairs down magenta


def picture(lidar, terrain_cost, scale=4, depth=None, profile=None):
    """-> RGB image (row 0 = top) of the LiDAR map with the terrain colours on the floor, depth obstacles in
    red, and the depth camera's ramps (blue), steps (dark red), drops (magenta), ground not seen (orange)."""
    grey = np.full(lidar.shape, 205, np.uint8)
    grey[(lidar >= 0) & (lidar < 25)] = 254
    grey[lidar >= 65] = 0
    img = np.stack([grey] * 3, axis=-1)
    for cost, colour in TERRAIN_COLOURS.items():
        m = (terrain_cost == cost) & (lidar < 65)
        img[m] = (0.35 * img[m] + 0.65 * np.array(colour)).astype(np.uint8)
    if depth is not None:
        img[(depth >= 50) & (lidar < 65)] = (220, 30, 30)
    if profile is not None:
        for lo, hi, colour in PROFILE_COLOURS:
            img[(profile >= lo) & (profile <= hi) & (lidar < 65)] = colour
    img = np.flipud(img)
    return np.kron(img, np.ones((scale, scale, 1), np.uint8)) if scale > 1 else img


def write(folder, lidar, res, x0, y0, terrain=None, terrain_res=0.1, terrain_x0=0.0, terrain_y0=0.0, scale=4,
          depth=None, depth_res=0.1, depth_x0=0.0, depth_y0=0.0,
          profile=None, profile_res=0.1, profile_x0=0.0, profile_y0=0.0):
    """Write every file. lidar, terrain, depth, profile: occupancy rows (row 0 = lowest y). -> list of lines for info.txt."""
    os.makedirs(folder, exist_ok=True)
    lidar = np.asarray(lidar, np.int16)
    t_cost = onto(lidar.shape, res, x0, y0, None if terrain is None else np.asarray(terrain, np.int16),
                  terrain_res, terrain_x0, terrain_y0, -1)
    d_grid = None if depth is None else onto(lidar.shape, res, x0, y0, np.asarray(depth, np.int16),
                                             depth_res, depth_x0, depth_y0, -1)
    p_grid = None if profile is None else onto(lidar.shape, res, x0, y0, np.asarray(profile, np.int16),
                                               profile_res, profile_x0, profile_y0, -1)
    cost = combine(lidar, t_cost, d_grid, p_grid)
    with open(os.path.join(folder, 'lidar.pgm'), 'wb') as f:
        f.write(to_pgm(lidar))
    with open(os.path.join(folder, 'lidar.yaml'), 'w') as f:
        f.write(map_yaml('lidar.pgm', res, x0, y0))
    with open(os.path.join(folder, 'cost.pgm'), 'wb') as f:      # the combined cost, for Nav2 (v54)
        f.write(cost_pgm(cost))
    with open(os.path.join(folder, 'cost.yaml'), 'w') as f:
        f.write(cost_yaml('cost.pgm', res, x0, y0))
    classes = np.zeros(lidar.shape, np.uint8)
    for cls, c in ((1, 0), (3, 60), (4, 100)):             # road and sidewalk share cost 0: saved as 1
        classes[t_cost == c] = cls
    np.savez_compressed(os.path.join(folder, 'layers.npz'), lidar=lidar.astype(np.int8), terrain_cost=t_cost.astype(np.int8),
                        terrain_class=classes, cost=cost.astype(np.int8), resolution=res, origin=np.array([x0, y0]),
                        terrain_raw=np.zeros((0, 0), np.int8) if terrain is None else np.asarray(terrain, np.int8),
                        terrain_resolution=terrain_res, terrain_origin=np.array([terrain_x0, terrain_y0]),
                        depth=(np.full(lidar.shape, -1, np.int8) if d_grid is None else d_grid.astype(np.int8)),
                        depth_raw=np.zeros((0, 0), np.int8) if depth is None else np.asarray(depth, np.int8),
                        depth_resolution=depth_res, depth_origin=np.array([depth_x0, depth_y0]),
                        cost_no_depth=combine(lidar, t_cost).astype(np.int8),       # LiDAR + terrain network only
                        profile=(np.full(lidar.shape, -1, np.int8) if p_grid is None else p_grid.astype(np.int8)),
                        profile_raw=np.zeros((0, 0), np.int8) if profile is None else np.asarray(profile, np.int8),
                        profile_resolution=profile_res, profile_origin=np.array([profile_x0, profile_y0]))
    try:
        import cv2
        cv2.imwrite(os.path.join(folder, 'picture.png'), picture(lidar, t_cost, scale, d_grid, p_grid)[:, :, ::-1])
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
    if depth is None:
        lines.append('depth layer: NOT SAVED (no /camera/obstacle_grid: launch with camera_grid:=true)')
    else:
        extra = int(((d_grid >= 50) & (lidar >= 0) & (lidar < 65)).sum())
        lines.append('depth layer: %d obstacle cells, %d of them where the LiDAR map shows free floor; %.0f m2 judged clear'
                     % (int((d_grid >= 50).sum()), extra, (d_grid == 0).sum() * res * res))
    if profile is None:
        lines.append('slopes and drops (depth): NOT SAVED (no /camera/profile_grid: camera_grid:=true, profile: true)')
    else:
        a = res * res
        lines.append('slopes and drops (depth): ramps %.1f m2, steps or stairs up %d cells, drops or stairs down %d cells, '
                     'ground not seen %d cells (shown orange, not in the cost)'
                     % (((p_grid >= 20) & (p_grid <= 60)).sum() * a, int((p_grid == 99).sum()), int((p_grid == 100).sum()),
                        int((p_grid == 80).sum())))
    lines.append('cost (layers.npz): -1 unknown, 0 free, 20-60 ramp or 60 grass, 100 blocked. cost_no_depth = LiDAR + terrain only')
    lines.append('for Nav2: cost.yaml + cost.pgm (mode raw: 0 free .. 100 blocked, 255 unknown), or on the air with '
                 'map_play.py <name> --cost  (static layer: trinary_costmap: false keeps the grades)')
    lines.append('files: lidar.pgm, lidar.yaml, cost.pgm, cost.yaml, layers.npz, ' + pic)
    with open(os.path.join(folder, 'info.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return lines


def layers_from(m, terrain=None, depth=None, profile=None):
    """OccupancyGrid messages -> the arguments write() takes (all but the folder)."""
    grid = lambda g: np.array(g.data, np.int16).reshape(g.info.height, g.info.width)
    out = dict(lidar=grid(m), res=m.info.resolution, x0=m.info.origin.position.x, y0=m.info.origin.position.y)
    for name, g in (('terrain', terrain), ('depth', depth), ('profile', profile)):
        if g is None:
            continue
        if g.header.frame_id != m.header.frame_id:
            print('LOOK: the %s layer is in frame %s, the map in %s: they will not line up.'
                  % (name, g.header.frame_id, m.header.frame_id))
        out.update({name: grid(g), name + '_res': g.info.resolution, name + '_x0': g.info.origin.position.x,
                    name + '_y0': g.info.origin.position.y})
    return out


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
    node.create_subscription(OccupancyGrid, '/camera/obstacle_grid', lambda m: got.__setitem__('depth', m), 2)
    node.create_subscription(OccupancyGrid, '/camera/profile_grid', lambda m: got.__setitem__('profile', m), 2)
    print('Waiting up to %.0f s for /map (and /terrain/grid, /camera/obstacle_grid) ...' % a.wait)
    t0 = time.time()
    while time.time() - t0 < a.wait and not ('map' in got and (('terrain' in got and 'depth' in got) or time.time() - t0 > 4.0)):
        rclpy.spin_once(node, timeout_sec=0.5)
    node.destroy_node()
    rclpy.shutdown()
    if 'map' not in got:
        sys.exit('No /map received. Is the launch running with localizer2:=true?')
    lines = write(folder, **layers_from(got['map'], got.get('terrain'), got.get('depth'), got.get('profile')))
    print('\n'.join(lines))
    print('Saved in %s' % folder)


if __name__ == '__main__':
    main()
