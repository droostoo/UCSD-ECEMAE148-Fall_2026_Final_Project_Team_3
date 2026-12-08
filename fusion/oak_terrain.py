#!/usr/bin/env python3
"""
oak_terrain.py - the camera with the terrain network, as one part of the launch.   (new in v39)

    godspeed.launch.py camera:=true terrain:=true

Before v39 the terrain network (terrain_ai/oak_dashboard.py) and the launch could not run together:
each needs the camera to itself, and the network needs a Python environment that ROS cannot load.
This node is the bridge. It starts oak_camera.py in the terrain environment
(/home/projects/terrain_ai/.venv), which owns the camera, and publishes what that sends back:

    /oak/stereo/image_raw           depth, 16-bit millimetres, lined up with the colour camera
    /oak/stereo/camera_info         its focal length and centre   (same names as the ROS camera
                                    driver, so depth_cloud.py and obstacle_grid.py work unchanged)
    /terrain/labels                 one class number per pixel (mono8; 255 = none), classes below
    /terrain/camera_info            focal length and centre of the labels picture
    /oak/rgb/image_raw/compressed   the colour picture the network saw (JPEG)
    /terrain/overlay/compressed     that picture with the classes painted over it (JPEG): the one
                                    to watch in Foxglove
    /oak/status                     text: link speed, picture rates

Classes (Cityscapes): 0 road, 1 sidewalk, 2 building, 3 wall, 4 fence, 5 pole, 6 traffic light,
7 traffic sign, 8 vegetation, 9 terrain, 10 sky, 11 person, 12 rider, 13 car, 14 truck, 15 bus,
16 train, 17 motorcycle, 18 bicycle.

The two halves talk over a private pipe between the two programs: no network port, no file.
If the camera half stops, this node says why (its last lines) and starts it again.
If the terrain network cannot start (no model stored and no internet), depth runs alone.
The first start of a model fetches it from Luxonis and needs the internet once.
"""
import collections
import json
import os
import signal
import struct
import subprocess
import threading
import time

MAGIC = b'OAK1'
HERE = os.path.dirname(os.path.abspath(__file__))
CAMERA_HALF = os.path.join(HERE, 'oak_camera.py')


def read_record(f):
    """One record from the camera half -> (header dict, payload bytes), or None at the end."""
    start = f.read(8)
    if len(start) < 8:
        return None
    if start[:4] != MAGIC:
        raise ValueError('not a record from oak_camera.py')
    (n,) = struct.unpack('<I', start[4:])
    if n > 1 << 20:
        raise ValueError('header too long')
    raw = f.read(n)
    if len(raw) < n:
        return None
    head = json.loads(raw.decode())
    size = int(head.get('n', 0))
    if size > 64 << 20:
        raise ValueError('payload too long')
    payload = f.read(size) if size else b''
    if len(payload) < size:
        return None
    return head, payload


def model_cache(candidates):
    """Where the terrain model is already stored, if anywhere; else the first place in the list."""
    for d in candidates:
        if os.path.isdir(os.path.join(d, '.depthai_cached_models')):
            return os.path.join(d, '.depthai_cached_models')
    return os.path.join(candidates[0], '.depthai_cached_models')


def camera_command(python, a):
    return [python, '-u', CAMERA_HALF, '--out-fd', '%d',
            '--terrain', '1' if a['terrain'] else '0', '--model', a['model'],
            '--width', str(a['width']), '--height', str(a['height']), '--depth-fps', str(a['depth_fps']),
            '--confidence', str(a['confidence']), '--speckle', '1' if a['speckle'] else '0',
            '--spatial', '1' if a['spatial'] else '0', '--jpeg-quality', str(a['jpeg_quality'])]


def info_fields(k, w, h):
    """(K as 9 numbers, P as 12, R as 9, D as 5) for a camera with no distortion left in the picture."""
    fx, fy, cx, cy = [float(v) for v in k]
    return ([fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0],
            [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0.0] * 5)


def main():
    import array

    import rclpy
    from rclpy.node import Node
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image
    from std_msgs.msg import String

    class OakTerrain(Node):
        def __init__(self):
            super().__init__('oak_terrain')
            p = self.declare_parameter
            self.python = str(p('python', '/home/projects/terrain_ai/.venv/bin/python').value)
            self.args = {'terrain': bool(p('terrain', True).value),
                         'model': str(p('model', 'luxonis/pp-liteseg:1024x512').value),
                         'width': int(p('width', 768).value), 'height': int(p('height', 432).value),
                         'depth_fps': float(p('depth_fps', 10.0).value),
                         'confidence': int(p('confidence', -1).value),
                         'speckle': bool(p('speckle_filter', False).value),
                         'spatial': bool(p('spatial_filter', False).value),
                         'jpeg_quality': int(p('jpeg_quality', 80).value)}
            self.frame = str(p('frame_id', 'oak_rgb_camera_optical_frame').value)
            self.status_every = float(p('status_log_s', 60.0).value)
            self.depth_pub = self.create_publisher(Image, p('depth_topic', '/oak/stereo/image_raw').value, 2)
            self.depth_info_pub = self.create_publisher(CameraInfo, p('info_topic', '/oak/stereo/camera_info').value, 2)
            self.labels_pub = self.create_publisher(Image, '/terrain/labels', 2)
            self.labels_info_pub = self.create_publisher(CameraInfo, '/terrain/camera_info', 2)
            self.colour_pub = self.create_publisher(CompressedImage, '/oak/rgb/image_raw/compressed', 2)
            self.overlay_pub = self.create_publisher(CompressedImage, '/terrain/overlay/compressed', 2)
            self.status_pub = self.create_publisher(String, '/oak/status', 2)
            self.records = collections.deque(maxlen=12)    # if this node falls behind, the oldest pictures go
            self.lines = collections.deque(maxlen=200)
            self.recent = collections.deque(maxlen=8)      # the camera half's last lines, for when it stops
            self.child, self.starts, self.next_start = None, 0, 0.0
            self.line_times = collections.deque(maxlen=30)
            self.quiet_until, self.last_status_log, self.first = 0.0, 0.0, {}
            self.create_timer(0.01, self.pump)
            self.create_timer(1.0, self.watch)
            self.start()

        # ---------------------------------------------------------------- the camera half
        def start(self):
            self.next_start = None
            if not os.path.exists(self.python):
                self.get_logger().error(
                    'The terrain Python environment is not there (%s). The camera is NOT running. '
                    'Start the launch with terrain:=false to use the ROS camera driver instead.' % self.python)
                return
            env = dict(os.environ)
            env.pop('PYTHONPATH', None)                    # ROS's Python packages do not belong in that environment
            home = os.path.dirname(os.path.dirname(os.path.dirname(self.python)))      # .../terrain_ai
            env.setdefault('DEPTHAI_ZOO_CACHE_PATH', model_cache(
                [home, '/home/projects/final_project/terrain_ai', '/home/projects/ros2_ws', '/home/projects',
                 os.path.expanduser('~')]))
            r, w = os.pipe()
            cmd = [c % w if c == '%d' else c for c in camera_command(self.python, self.args)]
            try:
                self.child = subprocess.Popen(cmd, pass_fds=(w,), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                              env=env, cwd=home if os.path.isdir(home) else None)
            except OSError as e:
                os.close(r)
                os.close(w)
                self.get_logger().error('Could not start the camera half (%s). Trying again in 10 s.' % e)
                self.next_start = time.monotonic() + 10.0
                return
            os.close(w)
            self.starts += 1
            self.first = {}
            threading.Thread(target=self.read_pictures, args=(os.fdopen(r, 'rb'),), daemon=True).start()
            threading.Thread(target=self.read_lines, args=(self.child.stdout,), daemon=True).start()
            if self.starts == 1:
                self.get_logger().info('Camera with terrain network starting (%s). The first pictures take 10 to 30 s.'
                                       % ('network ' + self.args['model'] if self.args['terrain'] else 'depth only'))

        def read_pictures(self, f):
            try:
                while True:
                    rec = read_record(f)
                    if rec is None:
                        return
                    self.records.append(rec)
            except Exception as e:
                self.lines.append('the pipe from the camera half broke (%s)' % e)
            finally:
                f.close()

        def read_lines(self, f):
            for raw in iter(f.readline, b''):
                self.lines.append(raw.decode(errors='replace').rstrip())

        def watch(self):
            now = time.monotonic()
            if self.child is not None and self.child.poll() is not None:
                code, self.child = self.child.returncode, None
                wait = min(30.0, 5.0 * self.starts)
                self.get_logger().error('The camera half stopped (exit %s). Its last lines:\n    %s\nStarting it again in %.0f s.'
                                        % (code, '\n    '.join(self.recent) or '(none)', wait))
                self.next_start = now + wait
            if self.child is None and self.next_start is not None and now >= self.next_start:
                self.start()

        def stop(self):
            c, self.child, self.next_start = self.child, None, None
            if c is None or c.poll() is not None:
                return
            c.send_signal(signal.SIGINT)                   # lets it close the camera properly
            try:
                c.wait(timeout=4.0)
            except subprocess.TimeoutExpired:
                c.kill()

        # ---------------------------------------------------------------- publishing
        def pump(self):
            while self.lines:
                line = self.lines.popleft()
                if not line.strip():
                    continue
                self.recent.append(line)
                now = time.monotonic()
                if now < self.quiet_until:
                    continue
                self.line_times.append(now)
                if len(self.line_times) == self.line_times.maxlen and now - self.line_times[0] < 10.0:
                    self.quiet_until = now + 60.0
                    self.get_logger().warn('The camera half is printing a lot: hiding its lines for 60 s.')
                    continue
                self.get_logger().info('camera: ' + line)
            while self.records:
                head, payload = self.records.popleft()
                kind = head.get('kind')
                if kind == 'depth':
                    self.publish_picture(self.depth_pub, self.depth_info_pub, head, payload, '16UC1', 2)
                elif kind == 'labels':
                    self.publish_picture(self.labels_pub, self.labels_info_pub, head, payload, 'mono8', 1)
                elif kind == 'jpeg':
                    m = CompressedImage()
                    m.header.stamp, m.header.frame_id = self.stamp(head), self.frame
                    m.format = 'jpeg'
                    m.data = array.array('B', payload)
                    (self.overlay_pub if head.get('name') == 'overlay' else self.colour_pub).publish(m)
                elif kind == 'status':
                    self.status_pub.publish(String(data=str(head.get('text', ''))))
                    now = time.monotonic()
                    if now - self.last_status_log >= self.status_every or 'status' not in self.first:
                        self.first['status'] = True
                        self.last_status_log = now
                        self.get_logger().info('Camera: ' + str(head.get('text', '')))

        def stamp(self, head):
            return Time(nanoseconds=int(float(head.get('t', time.time())) * 1e9)).to_msg()

        def publish_picture(self, pub, info_pub, head, payload, encoding, bytes_per_pixel):
            w, h = int(head['w']), int(head['h'])
            if len(payload) != w * h * bytes_per_pixel:
                return
            stamp = self.stamp(head)
            m = Image()
            m.header.stamp, m.header.frame_id = stamp, self.frame
            m.height, m.width, m.encoding, m.is_bigendian, m.step = h, w, encoding, 0, w * bytes_per_pixel
            m.data = array.array('B', payload)
            info = CameraInfo()
            info.header.stamp, info.header.frame_id = stamp, self.frame
            info.height, info.width, info.distortion_model = h, w, 'plumb_bob'
            info.k, info.p, info.r, info.d = info_fields(head['k'], w, h)
            info_pub.publish(info)
            pub.publish(m)
            if head['kind'] not in self.first:
                self.first[head['kind']] = True
                self.get_logger().info('First %s picture published (%d x %d).'
                                       % ('depth' if head['kind'] == 'depth' else 'terrain labels', w, h))

    rclpy.init()
    node = OakTerrain()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
