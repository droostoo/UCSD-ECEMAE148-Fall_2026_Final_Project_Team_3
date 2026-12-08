#!/usr/bin/env python3
"""
oak_camera.py - the half of the camera program that owns the OAK-D Lite.     (new in v39)

Runs in the terrain Python environment (/home/projects/terrain_ai/.venv: depthai 3.13 and
depthai_nodes, which ROS's own Python cannot load). It never touches ROS. It is started by
oak_terrain.py, which is the ROS half: this one sends it pictures over a private pipe, and
oak_terrain.py publishes them. No network port is opened.

The camera calls follow terrain_ai/oak_dashboard.py and terrain_ai/oak_rgbd_test.py (the team's
terrain network work, A. Stewart): same model, same nodes, same way of reading the results.
Added here: depth lined up with the colour camera, the camera's own figures for each picture
(focal length, centre), capture times, and a fall-back to depth alone if the network cannot start.

By hand, to see what the camera gives without ROS (stop the launch first: one program at a time):
    /home/projects/terrain_ai/.venv/bin/python oak_camera.py --check
prints the link speed, what started, and the picture rates for 20 s.

What it sends (to the file descriptor given with --out-fd):
    depth     16-bit millimetres, lined up with the colour camera
    labels    one class number per pixel (the 19 Cityscapes classes below; 255 = none)
    colour    JPEG of the picture the network saw
    overlay   JPEG of that picture with the classes painted over it
    status    rates, every 2 s
"""
import argparse
import json
import math
import os
import struct
import sys
import time

import numpy as np

MAGIC = b'OAK1'

CLASSES = ['road', 'sidewalk', 'building', 'wall', 'fence', 'pole', 'traffic light', 'traffic sign', 'vegetation',
           'terrain', 'sky', 'person', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle']
# the colours of terrain_ai/oak_dashboard.py (RGB), one per class
PALETTE = [[128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156], [190, 153, 153], [153, 153, 153],
           [250, 170, 30], [220, 220, 0], [0, 200, 0], [160, 100, 40], [70, 130, 180], [220, 20, 60], [255, 0, 0],
           [0, 0, 142], [0, 0, 70], [0, 60, 100], [0, 80, 100], [0, 0, 230], [119, 11, 32]]


def say(text):
    print(text, flush=True)


class Out:
    """Records to the ROS half: MAGIC, header length, header (JSON), payload."""

    def __init__(self, fd):
        self.fd = fd

    def send(self, head, payload=b''):
        if self.fd is None:
            return
        h = json.dumps(dict(head, n=len(payload))).encode()
        self._write(MAGIC + struct.pack('<I', len(h)) + h)
        if payload:
            self._write(payload)

    def _write(self, data):
        view = memoryview(data)
        while len(view):
            view = view[os.write(self.fd, view[:1 << 20]):]


def capture_time(dai, msg):
    """When this picture was taken, as ordinary clock time (seconds)."""
    try:
        age = (dai.Clock.now() - msg.getTimestamp()).total_seconds()
        if 0.0 <= age < 2.0:
            return time.time() - age
    except Exception:
        pass
    return time.time()


def intrinsics(msg, calib, socket, w, h):
    """fx, fy, cx, cy of a picture, and where the figures came from."""
    found = {}
    try:
        k = np.array(msg.getTransformation().getIntrinsicMatrix(), float)
        if k.shape == (3, 3) and k[0, 0] > 1.0:
            found['picture'] = [float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])]
    except Exception:
        pass
    try:
        k = np.array(calib.getCameraIntrinsics(socket, int(w), int(h)), float)
        if k.shape == (3, 3) and k[0, 0] > 1.0:
            found['calibration'] = [float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])]
    except Exception:
        pass
    text = lambda k: 'fx %.1f fy %.1f cx %.1f cy %.1f' % tuple(k)
    if 'picture' in found:
        note = 'from the picture itself'
        if 'calibration' in found:
            # The two differ by about 9% on this camera and the picture's own figures are the right
            # ones: the calibration was stored for a narrower crop of the sensor (3840 of its 4208
            # columns) than the picture is made from. fx 542.8 at 768 wide is a 70.6 degree view.
            note += '; the stored calibration, scaled, would give %s (not used)' % text(found['calibration'])
        return found['picture'], note
    if 'calibration' in found:
        return found['calibration'], 'from the stored calibration, scaled to this size'
    f = w / (2.0 * math.tan(math.radians(69.0 / 2.0)))
    return [f, f, w / 2.0, h / 2.0], 'ASSUMED (69 degree lens): the camera gave no figures'


def paint(labels, palette256):
    return palette256[labels]


class Rate:
    def __init__(self):
        self.n, self.since = 0, time.monotonic()

    def take(self):
        now = time.monotonic()
        r = self.n / max(now - self.since, 1e-6)
        self.n, self.since = 0, now
        return r


def depth_settings(stereo, a):
    """Depth settings, each one tried on its own. Left-right check and subpixel as config/oak.yaml had
    them for the ROS driver. Its confidence 200 and the two filters are OFF by default here: measured
    on the car on 7 Dec, the same scene gave a reading on 56% of pixels without them and 16% with."""
    asked, refused = [], []

    def attempt(name, fn):
        try:
            fn()
            asked.append(name)
        except Exception as e:
            refused.append('%s (%s)' % (name, type(e).__name__))

    attempt('left-right check', lambda: stereo.setLeftRightCheck(True))
    attempt('subpixel', lambda: stereo.setSubpixel(True))
    attempt('no extended range', lambda: stereo.setExtendedDisparity(False))
    if a.confidence >= 0:
        attempt('confidence %d' % a.confidence, lambda: stereo.initialConfig.setConfidenceThreshold(a.confidence))
    if a.speckle:
        attempt('speckle filter', lambda: setattr(stereo.initialConfig.postProcessing.speckleFilter, 'enable', True))
    if a.spatial:
        attempt('spatial filter', lambda: setattr(stereo.initialConfig.postProcessing.spatialFilter, 'enable', True))
    return asked, refused


def session(dai, Parsing, cv2, a, out, state):
    """One run of the camera. Parsing is depthai_nodes' ParsingNeuralNetwork, or None for depth alone."""
    palette = np.full((256, 3), 90, np.uint8)
    palette[:len(PALETTE)] = np.array(PALETTE, np.uint8)
    with dai.Pipeline() as pipeline:
        device = calib = None
        try:
            device = pipeline.getDefaultDevice()
            calib = device.readCalibration()
        except Exception as e:
            say('Could not read the camera\'s stored calibration (%s).' % e)

        rgb = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
        left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
        right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
        stereo = pipeline.create(dai.node.StereoDepth)
        asked, refused = depth_settings(stereo, a)
        left.requestOutput((640, 400), type=dai.ImgFrame.Type.GRAY8, fps=a.depth_fps).link(stereo.left)
        right.requestOutput((640, 400), type=dai.ImgFrame.Type.GRAY8, fps=a.depth_fps).link(stereo.right)
        aligned = True
        try:                                               # depth as the colour camera sees it
            rgb.requestOutput((a.width, a.height), fps=a.depth_fps).link(stereo.inputAlignTo)
        except Exception as e:
            aligned = False
            say('DEPTH NOT LINED UP WITH COLOUR (%s: %s): positions from depth are up to 4 cm off sideways.'
                % (type(e).__name__, e))

        mask_q = rgb_q = None
        if Parsing is not None:
            node, model = pipeline.create(Parsing), dai.NNModelDescription(a.model)
            try:                                           # the same picture rate as the depth side asks of this camera
                nn = node.build(rgb, model, fps=a.depth_fps)
            except TypeError:
                nn = node.build(rgb, model)                # exactly as terrain_ai/oak_dashboard.py calls it
            mask_q = nn.out.createOutputQueue(maxSize=4, blocking=False)
            rgb_q = nn.passthrough.createOutputQueue(maxSize=4, blocking=False)
        depth_q = stereo.depth.createOutputQueue(maxSize=1, blocking=False)

        pipeline.start()
        link = 'unknown'
        try:
            link = str(getattr(device.getUsbSpeed(), 'name', device.getUsbSpeed()))
        except Exception:
            pass
        usb = {'SUPER': 'USB 3', 'SUPER_PLUS': 'USB 3', 'HIGH': 'USB 2 (SLOW: use the USB 3 cable in a blue port)'}
        hello = ('Camera started: link %s; depth %s; terrain network %s.'
                 % (usb.get(link, link), 'lined up with colour' if aligned else 'NOT lined up with colour',
                    a.model if Parsing is not None else 'OFF'))
        say(hello)
        say('Depth settings asked for: %s.%s' % (', '.join(asked) or 'none',
                                                 (' Refused by this camera library: ' + ', '.join(refused) + '.') if refused else ''))
        out.send({'kind': 'hello', 'text': hello, 'link': link, 'aligned': aligned, 'terrain': Parsing is not None})

        depth_k = label_k = None
        depth_rate, label_rate = Rate(), Rate()
        rgb_buf, mask_buf = {}, {}
        valid, last_status, started, last_pair = 0.0, time.monotonic(), time.monotonic(), time.monotonic()
        told = set()
        end = started + a.seconds if a.check else None

        def once(key, text):
            if key not in told:
                told.add(key)
                say(text)

        while pipeline.isRunning():
            busy = False
            d = depth_q.tryGet()
            if d is not None:
                busy = True
                frame = d.getFrame()
                h, w = frame.shape[:2]
                if depth_k is None:
                    depth_k, note = intrinsics(d, calib, dai.CameraBoardSocket.CAM_A, w, h)
                    say('Depth pictures: %d x %d, fx %.1f fy %.1f cx %.1f cy %.1f (%s).' % (w, h, *depth_k, note))
                state['frames'] += 1
                depth_rate.n += 1
                valid = 100.0 * float(np.count_nonzero(frame[::8, ::8])) / max(frame[::8, ::8].size, 1)
                out.send({'kind': 'depth', 'w': int(w), 'h': int(h), 't': capture_time(dai, d), 'k': depth_k,
                          'aligned': aligned}, np.ascontiguousarray(frame, dtype='<u2').tobytes())

            if mask_q is not None:
                m, c = mask_q.tryGet(), rgb_q.tryGet()
                if c is not None:
                    rgb_buf[c.getSequenceNum()] = c
                if m is not None:
                    mask_buf[m.getSequenceNum()] = m
                common = rgb_buf.keys() & mask_buf.keys()
                pair = None
                if common:
                    seq = max(common)
                    pair = (mask_buf[seq], rgb_buf[seq])
                    for buf in (rgb_buf, mask_buf):
                        for key in [k for k in buf if k <= seq]:
                            del buf[key]
                elif mask_buf and time.monotonic() - last_pair > 3.0:
                    seq = max(mask_buf)                    # the colour picture never came: labels alone
                    pair = (mask_buf.pop(seq), None)
                    once('alone', 'Terrain labels are arriving without their colour picture: no overlay.')
                for buf in (rgb_buf, mask_buf):
                    while len(buf) > 8:
                        del buf[min(buf)]
                if pair is not None:
                    busy = True
                    last_pair = time.monotonic()
                    m, c = pair
                    mask = np.asarray(m.getCvMask()).squeeze()
                    if mask.ndim != 2:
                        once('shape', 'Terrain labels have an unexpected shape %s: not used.' % (mask.shape,))
                    else:
                        labels = np.where((mask >= 0) & (mask < len(CLASSES)), mask, 255).astype(np.uint8)
                        picture = c.getCvFrame() if c is not None else None
                        if picture is not None and labels.shape != picture.shape[:2] and cv2 is not None:
                            labels = cv2.resize(labels, (picture.shape[1], picture.shape[0]), interpolation=cv2.INTER_NEAREST)
                        h, w = labels.shape
                        t = capture_time(dai, c if c is not None else m)
                        if label_k is None:
                            label_k, note = intrinsics(c if c is not None else m, calib, dai.CameraBoardSocket.CAM_A, w, h)
                            say('Terrain labels: %d x %d, fx %.1f fy %.1f cx %.1f cy %.1f (%s).' % (w, h, *label_k, note))
                        label_rate.n += 1
                        state['frames'] += 1
                        out.send({'kind': 'labels', 'w': int(w), 'h': int(h), 't': t, 'k': label_k}, labels.tobytes())
                        if picture is not None and cv2 is not None:
                            quality = [cv2.IMWRITE_JPEG_QUALITY, a.jpeg_quality]
                            ok, jpg = cv2.imencode('.jpg', picture, quality)
                            if ok:
                                out.send({'kind': 'jpeg', 'name': 'colour', 't': t}, jpg.tobytes())
                            seg = cv2.cvtColor(paint(labels, palette), cv2.COLOR_RGB2BGR)
                            ok, jpg = cv2.imencode('.jpg', cv2.addWeighted(picture, 0.6, seg, 0.4, 0), quality)
                            if ok:
                                out.send({'kind': 'jpeg', 'name': 'overlay', 't': t}, jpg.tobytes())

            now = time.monotonic()
            if now - last_status >= 2.0:
                last_status = now
                dr, lr = depth_rate.take(), label_rate.take()
                text = 'depth %.1f pictures/s (%.0f%% of pixels have a reading)' % (dr, valid)
                text += ', terrain %.1f/s' % lr if mask_q is not None else ', terrain off'
                if a.check:
                    say(text)
                out.send({'kind': 'status', 'text': text, 'depth': dr, 'labels': lr, 'valid': valid,
                          'terrain': mask_q is not None, 'link': link})
                if dr == 0.0 and now - started > 8.0:
                    once('nodepth', 'NO DEPTH PICTURES are arriving from the camera.')
            if end is not None and now > end:
                break
            if not busy:
                time.sleep(0.002)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out-fd', type=int, default=None, help='file descriptor to send pictures to (set by oak_terrain.py)')
    ap.add_argument('--check', action='store_true', help='no output: print what the camera gives, then stop')
    ap.add_argument('--seconds', type=float, default=20.0, help='how long --check runs')
    ap.add_argument('--terrain', type=int, default=1, help='1 = run the terrain network, 0 = depth alone')
    ap.add_argument('--model', default='luxonis/pp-liteseg:1024x512')
    ap.add_argument('--width', type=int, default=768)
    ap.add_argument('--height', type=int, default=432)
    ap.add_argument('--depth-fps', type=float, default=10.0)
    ap.add_argument('--confidence', type=int, default=-1, help='0-255; -1 = leave the camera library\'s default')
    ap.add_argument('--speckle', type=int, default=0)
    ap.add_argument('--spatial', type=int, default=0)
    ap.add_argument('--jpeg-quality', type=int, default=80)
    a = ap.parse_args(argv)
    out = Out(None if a.check else a.out_fd)
    if not a.check and a.out_fd is None:
        ap.error('give --check (to look) or --out-fd (set by oak_terrain.py)')

    import depthai as dai
    try:
        import cv2
    except Exception as e:
        cv2 = None
        say('OpenCV is not in this Python (%s): no colour pictures or overlay, labels and depth only.' % e)
    Parsing = None
    if a.terrain:
        try:
            from depthai_nodes.node import ParsingNeuralNetwork as Parsing
        except Exception as e:
            say('TERRAIN OFF: depthai_nodes could not be loaded (%s). Depth only.' % e)
    say('Camera library depthai %s, numpy %s. Model cache: %s'
        % (getattr(dai, '__version__', '?'), np.__version__,
           os.environ.get('DEPTHAI_ZOO_CACHE_PATH', os.path.join(os.getcwd(), '.depthai_cached_models'))))

    state = {'frames': 0}
    try:
        for attempt in ([Parsing, None] if Parsing is not None else [None]):
            try:
                return session(dai, attempt, cv2, a, out, state)
            except (KeyboardInterrupt, BrokenPipeError):
                raise
            except Exception as e:
                if attempt is None or state['frames'] > 0:
                    raise                                  # depth alone failed too, or it broke while running
                say('TERRAIN OFF: the camera would not start with the terrain network (%s: %s). '
                    'The first start of a model needs the internet to fetch it. Trying depth alone in 4 s.'
                    % (type(e).__name__, e))
                time.sleep(4.0)
    except KeyboardInterrupt:
        return 0
    except BrokenPipeError:
        return 0                                           # the ROS half has gone: stop quietly
    return 0


if __name__ == '__main__':
    sys.exit(main())
