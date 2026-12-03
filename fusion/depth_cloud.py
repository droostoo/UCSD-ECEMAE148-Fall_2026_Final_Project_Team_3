#!/usr/bin/env python3
"""
depth_cloud.py - turn the camera's depth image into a light 3D point cloud.

The OAK-D driver publishes depth as an image (one distance per pixel). This
converts it into 3D points, keeping only every Nth pixel and a few clouds per
second, so it is cheap for the Pi and small enough to view over Wi-Fi.

    depth image  (/oak/stereo/image_raw,   16-bit millimetres or 32-bit metres)
    camera info  (/oak/stereo/camera_info, lens focal length and centre)
        ->  /oak/points_view  (sensor_msgs/PointCloud2, x y z in metres)

Points are in the depth image's own frame (camera optical frame: x right,
y down, z forward). The driver's transforms place that frame on the car.

Run (normally from godspeed.launch.py camera:=true):
    python3 depth_cloud.py --ros-args -r __node:=depth_cloud --params-file config/fusion.yaml
"""
import time

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField


def depth_to_metres(data, height, width, step, encoding, big_endian=False):
    """Raw image bytes -> float32 array (height, width) in metres. 0 = no reading."""
    enc = encoding.lower()
    if enc in ('16uc1', 'mono16'):
        dt = np.dtype('>u2' if big_endian else '<u2')
        scale = 0.001
    elif enc == '32fc1':
        dt = np.dtype('>f4' if big_endian else '<f4')
        scale = 1.0
    else:
        raise ValueError(f'unsupported depth encoding: {encoding}')
    row = np.frombuffer(bytes(data), dtype=dt).reshape(height, step // dt.itemsize)
    d = row[:, :width].astype(np.float32) * scale
    return np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)


def scaled_intrinsics(k, info_w, info_h, img_w, img_h):
    """(fx, fy, cx, cy) from a camera_info K, rescaled if the image size differs."""
    fx, fy, cx, cy = k[0], k[4], k[2], k[5]
    if info_w and info_h and (info_w != img_w or info_h != img_h):
        sx, sy = img_w / info_w, img_h / info_h
        fx, cx, fy, cy = fx * sx, cx * sx, fy * sy, cy * sy
    return fx, fy, cx, cy


def depth_to_points(depth_m, fx, fy, cx, cy, step=4, min_range=0.35, max_range=6.0):
    """Depth image in metres -> (N, 3) float32 points in the optical frame."""
    d = depth_m[::step, ::step]
    v, u = np.mgrid[0:depth_m.shape[0]:step, 0:depth_m.shape[1]:step]
    ok = (d >= min_range) & (d <= max_range)
    z = d[ok]
    x = (u[ok] - cx) / fx * z
    y = (v[ok] - cy) / fy * z
    return np.stack([x, y, z], axis=1).astype(np.float32)


def make_cloud(points, header):
    msg = PointCloud2()
    msg.header = header
    msg.height = 1
    msg.width = int(points.shape[0])
    msg.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                  for i, n in enumerate('xyz')]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12 * msg.width
    msg.is_dense = True
    msg.data = points.astype('<f4').tobytes()
    return msg


class DepthCloud(Node):
    def __init__(self):
        super().__init__('depth_cloud')
        p = self.declare_parameter
        depth_topic = p('depth_topic', '/oak/stereo/image_raw').value
        info_topic = p('info_topic', '/oak/stereo/camera_info').value
        cloud_topic = p('cloud_topic', '/oak/points_view').value
        self.step = max(1, int(p('decimation', 4).value))
        self.period = 1.0 / max(0.1, float(p('max_rate_hz', 5.0).value))
        self.min_range = float(p('min_range', 0.35).value)
        self.max_range = float(p('max_range', 6.0).value)
        self.info = None
        self.last = 0.0
        self.count = 0
        self.pub = self.create_publisher(PointCloud2, cloud_topic, 2)
        self.create_subscription(CameraInfo, info_topic, self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image, depth_topic, self.on_depth, qos_profile_sensor_data)
        self.create_timer(10.0, self.check)
        self.depth_topic, self.info_topic = depth_topic, info_topic
        self.get_logger().info(
            f'{depth_topic} -> {cloud_topic}: every {self.step}th pixel, '
            f'up to {1.0 / self.period:.0f} clouds/s, {self.min_range}-{self.max_range} m')

    def on_info(self, msg: CameraInfo):
        self.info = msg

    def check(self):
        if self.count == 0:
            missing = self.info_topic if self.info is None else self.depth_topic
            self.get_logger().warn(
                f'No point cloud yet: waiting for {missing}. '
                f'Check the camera driver is running (ros2 topic list | grep oak).')

    def on_depth(self, msg: Image):
        now = time.monotonic()
        if self.info is None or now - self.last < self.period:
            return
        self.last = now
        try:
            depth = depth_to_metres(msg.data, msg.height, msg.width, msg.step,
                                    msg.encoding, bool(msg.is_bigendian))
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=10.0)
            return
        fx, fy, cx, cy = scaled_intrinsics(self.info.k, self.info.width, self.info.height,
                                           msg.width, msg.height)
        if fx <= 0 or fy <= 0:
            return
        pts = depth_to_points(depth, fx, fy, cx, cy, self.step, self.min_range, self.max_range)
        self.pub.publish(make_cloud(pts, msg.header))
        self.count += 1
        if self.count == 1:
            self.get_logger().info(
                f'First cloud: {pts.shape[0]} points from a {msg.width}x{msg.height} '
                f'{msg.encoding} depth image, frame {msg.header.frame_id}')


def main():
    rclpy.init()
    node = DepthCloud()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
