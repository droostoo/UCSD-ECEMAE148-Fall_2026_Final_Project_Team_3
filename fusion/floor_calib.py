#!/usr/bin/env python3
"""
floor_calib.py - measure the camera's real height and tilt from the floor it sees.

The camera's depth image contains a lot of floor. This fits a flat plane to those
points and reports, relative to that plane:
    height  - how far the camera is above the floor
    pitch   - how far the camera points below level
    roll    - how far the camera leans to one side

Use it with the car standing on its wheels on a flat floor, loaded as it will
drive (battery in), with at least 1.5 m of clear floor ahead. A matte, textured
floor works best; on a glossy floor lay down cardboard, paper or a rug.

Needs the camera running:
    ros2 launch /home/projects/final_project/fusion/godspeed.launch.py camera:=true motors:=false
Then:
    python3 floor_calib.py            # average over 30 frames, then print the result
    python3 floor_calib.py --live     # keep printing once a second; press down on the
                                      # car to see how much the suspension changes things
Keep hands and objects out of the camera's view (the LiDAR is right in front of it):
anything there hides the floor.
"""
import argparse
import math
import os
import re

import numpy as np

from depth_cloud import depth_to_metres, depth_to_points, scaled_intrinsics

HERE = os.path.dirname(os.path.realpath(__file__))


def fit_floor(points, rng, iters=400, thresh=0.02, min_up=0.8, sample=4000):
    """Fit the floor plane to (N, 3) points in the camera optical frame
    (x right, y down, z forward).

    Returns (normal, height, inlier_fraction) or None. `normal` is the unit
    vector pointing up from the floor, in camera coordinates; `height` is the
    camera's distance above the plane in metres."""
    n_pts = points.shape[0]
    if n_pts < 200:
        return None
    sub = points[rng.choice(n_pts, min(sample, n_pts), replace=False)].astype(np.float64)
    idx = rng.integers(0, sub.shape[0], size=(iters, 3))
    p1, p2, p3 = sub[idx[:, 0]], sub[idx[:, 1]], sub[idx[:, 2]]
    normals = np.cross(p2 - p1, p3 - p1)
    length = np.linalg.norm(normals, axis=1)
    good = length > 1e-9
    normals[good] /= length[good][:, None]
    flip = normals[:, 1] > 0                       # make every normal point up (image-up is -y)
    normals[flip] *= -1
    d = -np.einsum('ij,ij->i', normals, p1)        # plane: n.p + d = 0, camera at the origin
    # floor-like only: roughly "up" in the image, and below the camera
    good &= (-normals[:, 1] >= min_up) & (d > 0.05)
    if not good.any():
        return None
    dist = np.abs(sub @ normals[good].T + d[good])           # (points, candidates)
    best = np.argmax((dist < thresh).sum(axis=0))
    n0, d0 = normals[good][best], d[good][best]
    # refine on every point close to the best candidate (least squares, twice)
    pts = points.astype(np.float64)
    for _ in range(2):
        inl = np.abs(pts @ n0 + d0) < thresh
        if inl.sum() < 100:
            return None
        c = pts[inl].mean(axis=0)
        n0 = np.linalg.svd(pts[inl] - c, full_matrices=False)[2][-1]
        if n0[1] > 0:
            n0 = -n0
        d0 = -float(n0 @ c)
    inl = np.abs(pts @ n0 + d0) < thresh
    return n0, d0, float(inl.mean())


def tilt_from_normal(n):
    """Up-vector in camera coordinates -> (pitch_down_deg, roll_deg).
    roll > 0 means the camera's right side is higher than its left."""
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -n[2]))))
    roll = math.degrees(math.atan2(n[0], -n[1]))
    return pitch, roll


def roll_text(roll):
    if abs(roll) < 0.05:
        return 'level'
    return f'{abs(roll):.1f} deg, right side {"higher" if roll > 0 else "lower"}'


def fit_problems(height, pitch, inlier_frac, pitch_std, live=False):
    """Reasons a result can't be trusted (empty list = fine). Thresholds are
    deliberately loose: a good floor gives >90% inliers and <0.1 deg spread."""
    out = []
    if inlier_frac < 0.80:
        out.append(f'only {inlier_frac * 100:.0f}% of points lie on one plane (a clear floor gives over 90%)')
    if not 0.15 <= height <= 0.40:
        out.append(f'the fitted plane is {height * 100:.1f} cm below the camera; the car\'s camera '
                   f'is about 26 cm up, so this is not the floor')
    if not -5.0 <= pitch <= 30.0:
        out.append(f'the camera would be pitched {pitch:.1f} deg, which is not physically possible here')
    if not live and pitch_std > 0.5:
        out.append(f'the result wandered by {pitch_std:.1f} deg between frames (a good fit varies by under 0.1)')
    return out


def live_line(res, since_image, since_fit):
    """One line for --live. Says so plainly when the reading is not fresh."""
    if since_image > 2.0:
        return 'NO DEPTH IMAGES for %.0f s - is the camera driver still running?' % since_image
    if since_fit > 1.5:
        return 'no floor in view for %.0f s - is something in front of the camera?' % since_fit
    h, p, r, _ = res[-1]
    hs, ps = [x[0] for x in res], [x[1] for x in res]
    return (f'height {h * 100:5.1f} cm  pitch {p:5.2f} deg  roll {r:+5.2f} deg  | '
            f'so far: height {min(hs) * 100:.1f}-{max(hs) * 100:.1f} cm, '
            f'pitch {min(ps):.2f}-{max(ps):.2f} deg')


def mount_line(cur, height, pitch_deg, roll_deg):
    """The SENSOR_MOUNTS line for the camera. roll_deg is as reported here
    (positive = right side higher); the file uses positive = right side lower."""
    return (f"    'camera':  ({cur[0]:.3f}, {cur[1]:.3f}, {height:.3f}, {cur[3]:.1f}, "
            f"{math.radians(pitch_deg):.3f}, {-math.radians(roll_deg):.3f}),")


def current_mount():
    """(x, y, z, yaw, pitch, roll) of the camera as written in fusion.launch.py, or None."""
    try:
        text = open(os.path.join(HERE, 'fusion.launch.py')).read()
        m = re.search(r"'camera':\s*\(([^)]*)\)", text)
        return tuple(float(v) for v in m.group(1).split(','))
    except Exception:  # noqa: BLE001 - comparison is optional
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--live', action='store_true', help='keep printing once a second')
    ap.add_argument('--frames', type=int, default=30)
    ap.add_argument('--depth-topic', default='/oak/stereo/image_raw')
    ap.add_argument('--info-topic', default='/oak/stereo/camera_info')
    ap.add_argument('--max-range', type=float, default=2.5, help='only use floor closer than this (m)')
    a = ap.parse_args()

    import time
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image

    rclpy.init()
    node = Node('floor_calib')
    rng = np.random.default_rng(0)
    state = {'info': None, 'results': [], 'last': 0.0, 'frames': 0,
             'last_image': 0.0, 'last_fit': 0.0}

    def on_info(msg):
        state['info'] = msg

    def on_depth(msg):
        if state['info'] is None:
            return
        now = time.monotonic()
        state['last_image'] = now
        if now - state['last'] < 0.2:               # 5 fits a second is plenty
            return
        state['last'] = now
        state['frames'] += 1
        depth = depth_to_metres(msg.data, msg.height, msg.width, msg.step,
                                msg.encoding, bool(msg.is_bigendian))
        info = state['info']
        fx, fy, cx, cy = scaled_intrinsics(info.k, info.width, info.height, msg.width, msg.height)
        pts = depth_to_points(depth, fx, fy, cx, cy, step=2, min_range=0.35, max_range=a.max_range)
        pts = pts[pts[:, 1] > 0]                    # below the lens axis: where the floor is
        fit = fit_floor(pts, rng)
        if fit is not None:
            n, h, frac = fit
            state['results'].append((h, *tilt_from_normal(n), frac))
            state['last_fit'] = time.monotonic()

    node.create_subscription(CameraInfo, a.info_topic, on_info, qos_profile_sensor_data)
    node.create_subscription(Image, a.depth_topic, on_depth, qos_profile_sensor_data)

    print(f'Waiting for depth images on {a.depth_topic} ...')
    t0 = time.monotonic()
    shown = 0
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.5)
            res = state['results']
            if not res and time.monotonic() - t0 > 15:
                why = ('no depth images arrived - is the camera running? (ros2 topic list | grep oak)'
                       if state['frames'] == 0 else
                       'depth images arrive but no floor was found - is there 1.5 m of clear, '
                       'matte floor ahead of the car?')
                print('Nothing yet: ' + why)
                t0 = time.monotonic()
            if a.live:
                now = time.monotonic()
                if res and now - shown >= 1.0:
                    shown = now
                    print(live_line(res, now - state['last_image'], now - state['last_fit']))
            elif len(res) >= a.frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    res = np.array(state['results'])
    if res.shape[0] < 5:
        print('Not enough good frames for a result.')
        return
    h, p, r, f = np.median(res, axis=0)
    hs, ps, rs = res[:, 0].std(), res[:, 1].std(), res[:, 2].std()
    problems = fit_problems(h, p, f, ps, a.live)
    if problems:
        print(f'\nNo reliable floor found over {res.shape[0]} frames:')
        for why in problems:
            print('  - ' + why)
        print('Give the camera 1.5 m of clear, flat, matte floor (lay down cardboard or a rug '
              'on glossy planks), keep hands out of view, and run it again.')
        return
    print(f'\nFloor fit over {res.shape[0]} frames ({f * 100:.0f}% of the points lie on the floor plane):')
    print(f'  camera height above floor: {h * 100:.1f} cm   (varies by {hs * 1000:.0f} mm)')
    print(f'  camera pitch, down:        {p:.2f} deg  (varies by {ps:.2f})')
    print(f'  camera roll:               {roll_text(r)}  (varies by {rs:.2f})')
    if a.live:
        print(f'  range seen while live: height {res[:, 0].min() * 100:.1f}-{res[:, 0].max() * 100:.1f} cm, '
              f'pitch {res[:, 1].min():.2f}-{res[:, 1].max():.2f} deg, '
              f'roll {res[:, 2].min():+.2f} to {res[:, 2].max():+.2f} deg')
    cur = current_mount()
    if cur:
        cur_roll = cur[5] if len(cur) > 5 else 0.0
        print(f'  in use now:                height {cur[2] * 100:.1f} cm, pitch {math.degrees(cur[4]):.2f} deg, '
              f'roll {roll_text(-math.degrees(cur_roll))}')
        print('Line for SENSOR_MOUNTS in fusion.launch.py:')
        print(mount_line(cur, h, p, r))

if __name__ == '__main__':
    main()
