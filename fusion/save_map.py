#!/usr/bin/env python3
"""
save_map.py - save the map that slam_toolbox is building as a picture.

    python3 save_map.py                  # writes map.png and map_info.txt here
    python3 save_map.py --name kitchen   # writes kitchen.png and kitchen_info.txt

White = free floor, black = obstacle, grey = not seen yet.
The picture is drawn 4x larger than the map so it's easy to look at;
map_info.txt gives the real scale.
"""
import argparse
import sys

import numpy as np

UNKNOWN, FREE, OCCUPIED = 205, 254, 0


def grid_to_image(data, width, height, scale=4):
    """OccupancyGrid data (row 0 = bottom) -> uint8 image (row 0 = top)."""
    g = np.asarray(data, dtype=np.int16).reshape(height, width)
    img = np.full(g.shape, UNKNOWN, dtype=np.uint8)
    known = g >= 0
    # 0 = free -> white, 100 = occupied -> black, in between -> shades
    img[known] = (FREE - (g[known].clip(0, 100) * FREE) // 100).astype(np.uint8)
    img = np.flipud(img)                       # map y points up; image rows go down
    if scale > 1:
        img = np.kron(img, np.ones((scale, scale), dtype=np.uint8))
    return img


def map_stats(data):
    g = np.asarray(data, dtype=np.int16)
    return {'free': int((g == 0).sum()), 'occupied': int((g >= 65).sum()),
            'unknown': int((g < 0).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='map')
    ap.add_argument('--topic', default='/map')
    ap.add_argument('--scale', type=int, default=4)
    ap.add_argument('--wait', type=float, default=15.0)
    a = ap.parse_args()

    import cv2
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from nav_msgs.msg import OccupancyGrid

    rclpy.init()
    node = Node('save_map')
    got = []
    # Try to get the last map that was published; otherwise wait for the next one.
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(OccupancyGrid, a.topic, got.append, qos)
    qos_v = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.VOLATILE)
    node.create_subscription(OccupancyGrid, a.topic, got.append, qos_v)
    print(f'Waiting up to {a.wait:.0f} s for {a.topic} ...')
    import time
    t0 = time.time()
    while not got and time.time() - t0 < a.wait:
        rclpy.spin_once(node, timeout_sec=0.5)
    node.destroy_node()
    rclpy.shutdown()
    if not got:
        print('No map received. Is localizer2.launch.py running and has the car moved?')
        sys.exit(1)

    m = got[-1]
    info = m.info
    img = grid_to_image(m.data, info.width, info.height, a.scale)
    cv2.imwrite(f'{a.name}.png', img)
    s = map_stats(m.data)
    res = info.resolution
    lines = [
        f'map size: {info.width * res:.1f} m x {info.height * res:.1f} m '
        f'({info.width} x {info.height} cells of {res * 100:.0f} cm)',
        f'picture: {img.shape[1]} x {img.shape[0]} pixels, '
        f'1 pixel = {res * 100 / a.scale:.2f} cm',
        f'map origin (bottom-left corner): x={info.origin.position.x:.2f} m, '
        f'y={info.origin.position.y:.2f} m',
        f'cells: {s["free"]} free, {s["occupied"]} occupied, {s["unknown"]} unseen',
        f'area seen as free floor: {s["free"] * res * res:.1f} m2',
    ]
    with open(f'{a.name}_info.txt', 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'Saved {a.name}.png and {a.name}_info.txt')


if __name__ == '__main__':
    main()
