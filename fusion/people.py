#!/usr/bin/env python3
"""
people.py - where the people in front of the car are, for the navigator.                  (new in v56)

    /terrain/labels  (the terrain network: 11 person, 12 rider)   +   /oak/stereo/image_raw (depth)
        ->  /people/points   one point per person, in the car's frame (base_link), sent for EVERY
                             labels picture, also when nobody is seen (so a listener knows it is fresh)
            /people/status   text, once a second

Cheap by design: no second network. The terrain network already labels every pixel; this takes the
pixels it calls person or rider, groups them, and reads how far each group is from the depth picture.
A group counts as a person when it is big enough, the depth of it is known, it reaches 0.4 m above the
ground and what is seen of it is at least 0.5 m tall (so mislabelled floor or a small red thing is not).

MEASURED on 40 pictures of plaza2 (night, camera 26 cm up), looked at by eye: THE NETWORK'S PERSON LABEL IS
WEAK FROM THIS HEIGHT. It marked a red chair and a bag as people, and in one picture left unlabelled what look
like two pairs of legs 3 m away (Yozawin recalls nobody being there; either way the label was wrong). So this is EXTRA room around what it does find, not the car's protection
from people: that is the LiDAR and the depth obstacles, which see legs as obstacles whatever they are called.
LIMITS: only people the camera sees (about 70 degrees ahead, 0.35 to 8 m), at the terrain network's
picture rate; a person side-on to a wall may be merged with the wall by the depth. NOT RUN ON THE CAR.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import map_core as mc

PERSON = (11, 12)


def find_people(labels, kl, depth_mm, kd, mount=mc.CAMERA, shrink=4, min_pixels=10, min_depth=0.25,
                near=0.35, far=8.0, min_height=0.4, min_tall=0.5):
    """labels (h, w) class per pixel with its (fx, fy, cx, cy); depth (h, w) mm with its (fx, fy, cx, cy).
    -> list of (x forward, y left, width, distance) in the car's frame, nearest first."""
    import cv2
    small = labels[::shrink, ::shrink]
    mask = np.isin(small, PERSON).astype(np.uint8)
    if mask.sum() < min_pixels:
        return []
    joined = cv2.dilate(mask, np.ones((3, 3), np.uint8))       # a person the network labelled in pieces is one person
    n, blob = cv2.connectedComponents(joined, connectivity=8)
    blob = blob * mask
    r_car, t_car = mc.camera_on_car(mount)
    out = []
    for b in range(1, n):
        v, u = np.nonzero(blob == b)
        if len(u) < min_pixels:
            continue
        ax = (u * shrink - kl[2]) / kl[0]                    # the ray of each pixel: the two pictures are
        ay = (v * shrink - kl[3]) / kl[1]                    # the same camera at different sizes
        ud = np.round(ax * kd[0] + kd[2]).astype(int)
        vd = np.round(ay * kd[1] + kd[3]).astype(int)
        ok = (ud >= 0) & (vd >= 0) & (ud < depth_mm.shape[1]) & (vd < depth_mm.shape[0])
        z = np.zeros(len(u), np.float32)
        z[ok] = depth_mm[vd[ok], ud[ok]] / 1000.0
        ok &= (z >= near) & (z <= far)
        if ok.sum() < max(3, min_depth * len(u)):
            continue
        mid = float(np.median(z[ok]))
        ok &= np.abs(z - mid) < 0.4                          # the person, not what is behind the outline
        p = np.stack([ax[ok] * z[ok], ay[ok] * z[ok], z[ok]], axis=1) @ r_car.T + t_car
        if p[:, 2].max() < min_height or (v.max() - v.min()) * shrink * mid / kl[1] < min_tall:   # tall by its outline: depth is patchy at night
            continue
        x, y = float(np.median(p[:, 0])), float(np.median(p[:, 1]))
        out.append((x, y, float(p[:, 1].max() - p[:, 1].min()), math.hypot(x, y)))
    return sorted(out, key=lambda q: q[3])


def main():
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
    from std_msgs.msg import String

    class People(Node):
        def __init__(self):
            super().__init__('people')
            self.kl = self.kd = self.depth = None
            self.seen = self.pictures = self.no_depth = 0
            self.nearest = None
            self.create_subscription(CameraInfo, '/terrain/camera_info', lambda m: setattr(self, 'kl', (m.k[0], m.k[4], m.k[2], m.k[5])), 2)
            self.create_subscription(CameraInfo, '/oak/stereo/camera_info', lambda m: setattr(self, 'kd', (m.k[0], m.k[4], m.k[2], m.k[5])), 2)
            self.create_subscription(Image, '/oak/stereo/image_raw', lambda m: setattr(self, 'depth', m), 2)
            self.create_subscription(Image, '/terrain/labels', self.on_labels, 2)
            self.pub = self.create_publisher(PointCloud2, '/people/points', 2)
            self.status = self.create_publisher(String, '/people/status', 2)
            self.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate('xyz')]
            self.create_timer(1.0, self.report)

        def on_labels(self, msg):
            d = self.depth
            if self.kl is None or self.kd is None or d is None or msg.encoding != 'mono8':
                return
            age = abs((msg.header.stamp.sec - d.header.stamp.sec) + (msg.header.stamp.nanosec - d.header.stamp.nanosec) * 1e-9)
            if age > 0.3:
                self.no_depth += 1
                return
            labels = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width]
            depth = np.frombuffer(d.data, np.uint16).reshape(d.height, d.step // 2)[:, :d.width]
            found = find_people(labels, self.kl, depth, self.kd)
            self.pictures += 1
            self.seen += len(found)
            self.nearest = found[0][3] if found else self.nearest
            pts = np.array([[x, y, 0.0] for x, y, _, _ in found], '<f4').reshape(-1, 3)
            c = PointCloud2()
            c.header.stamp, c.header.frame_id = msg.header.stamp, 'base_link'
            c.height, c.width, c.fields = 1, len(pts), self.fields
            c.is_bigendian, c.point_step, c.row_step, c.is_dense = False, 12, 12 * len(pts), True
            c.data = pts.tobytes()
            self.pub.publish(c)

        def report(self):
            if not self.pictures:
                text = 'PEOPLE: no pictures yet' + (' (depth and labels more than 0.3 s apart)' if self.no_depth else '')
            elif self.seen:
                text = 'PEOPLE: %d seen in %d pictures, nearest %.1f m' % (self.seen, self.pictures, self.nearest)
            else:
                text = 'PEOPLE: nobody in %d pictures' % self.pictures
            self.status.publish(String(data=text))
            self.seen = self.pictures = self.no_depth = 0

    rclpy.init()
    node = People()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()


if __name__ == '__main__':
    main()
