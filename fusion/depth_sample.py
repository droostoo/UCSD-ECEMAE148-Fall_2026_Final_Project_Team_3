#!/usr/bin/env python3
"""
depth_sample.py - take a small sample of camera pictures out of a recording, to check and tune the
depth layer on what the camera really saw.                                         (new in v47)

    python3 depth_sample.py <recording>                    40 depth pictures spread over the drive
    python3 depth_sample.py /home/projects/bags/plaza2 --count 40
    python3 depth_sample.py /home/projects/bags/plaza2 --at 312 --at 318 --at 455      near these seconds
    python3 depth_sample.py --selftest                     check the picking and the file, no recording

Writes ONE file, /home/projects/maps/<recording name>_depth_sample.npz (about 10 to 15 MB for 40):
    depth       (n, rows, cols) uint16, millimetres, 0 = no reading       exactly as recorded
    t           (n,) seconds into the recording
    k, size     the lens of the depth picture (fx, fy, cx, cy) and its width, height
    labels      (n, rows, cols) uint8: the terrain network's picture nearest in time (255 = none)
    labels_k, labels_dt
    jpeg_i      the colour picture nearest in time, as recorded (JPEG bytes), so a person can see
    jpeg_dt     what the scene was; how far in time it is from the depth picture
Reads only. The car's launch may be running or not. It goes through the whole recording once, so
it takes a minute or two on a long one.
"""
import argparse
import os
import sys

import numpy as np

DEPTH, INFO = '/oak/stereo/image_raw', '/oak/stereo/camera_info'
LABELS, LABELS_INFO = '/terrain/labels', '/terrain/camera_info'
JPEG = '/oak/rgb/image_raw/compressed'
OUT_DIR = '/home/projects/maps'


def targets(duration, count, at):
    """Seconds into the recording at which a depth picture is wanted, in order."""
    if at:
        return sorted(float(a) for a in at)
    count = max(1, int(count))
    return [duration * (i + 0.5) / count for i in range(count)]


class Picker:
    """Keeps, for each wanted time, the first depth picture at or after it, and for each kept depth
    picture the label picture and the colour picture nearest in time."""

    def __init__(self, wanted):
        self.wanted = list(wanted)
        self.depth = []                    # (t, array)
        self.near = {'labels': [], 'jpeg': []}     # per kept depth picture: (|dt|, payload) or None
        self.last = {'labels': None, 'jpeg': None}  # newest (t, payload) seen of each kind

    def want_depth(self, t):
        return len(self.depth) < len(self.wanted) and t >= self.wanted[len(self.depth)]

    def add_depth(self, t, array):
        self.depth.append((t, array))
        for kind in self.near:
            last = self.last[kind]
            self.near[kind].append(None if last is None else (abs(last[0] - t), last[1]))

    def add_other(self, kind, t, payload):
        """payload: a function that returns the picture (so that only the ones kept are decoded)."""
        self.last[kind] = (t, payload)
        slots = self.near[kind]
        for i in range(len(slots) - 1, -1, -1):          # newest kept depth pictures first
            dt = abs(self.depth[i][0] - t)
            if dt > 2.0:
                break
            if slots[i] is None or dt < slots[i][0]:
                slots[i] = (dt, payload)

    def done(self, t):
        return len(self.depth) == len(self.wanted) and t > self.depth[-1][0] + 2.0


def pack(picker, k, size, labels_k):
    """-> the dict of arrays that is saved."""
    n = len(picker.depth)
    out = dict(t=np.array([t for t, _ in picker.depth]), k=np.asarray(k, np.float64), size=np.asarray(size, np.int32),
               depth=np.stack([d for _, d in picker.depth]) if n else np.zeros((0, 0, 0), np.uint16),
               labels_k=np.asarray(labels_k if labels_k is not None else [0, 0, 0, 0], np.float64))
    lab = [None if s is None else (s[0], s[1]()) for s in picker.near['labels']]
    shape = next((l[1].shape for l in lab if l is not None), (1, 1))
    out['labels'] = np.stack([np.full(shape, 255, np.uint8) if l is None else l[1] for l in lab]) if n else np.zeros((0, 1, 1), np.uint8)
    out['labels_dt'] = np.array([np.nan if l is None else l[0] for l in lab])
    out['jpeg_dt'] = np.array([np.nan if s is None else s[0] for s in picker.near['jpeg']])
    for i, s in enumerate(picker.near['jpeg']):
        if s is not None:
            out['jpeg_%d' % i] = np.frombuffer(bytes(s[1]()), np.uint8)
    return out


def depth_mm(msg):
    """sensor_msgs/Image (16UC1 millimetres or 32FC1 metres) -> uint16 millimetres."""
    enc = msg.encoding.lower()
    if enc in ('16uc1', 'mono16'):
        dt = np.dtype('>u2' if msg.is_bigendian else '<u2')
        a = np.frombuffer(bytes(msg.data), dt).reshape(msg.height, msg.step // 2)[:, :msg.width]
        return a.astype(np.uint16)
    if enc == '32fc1':
        dt = np.dtype('>f4' if msg.is_bigendian else '<f4')
        a = np.frombuffer(bytes(msg.data), dt).reshape(msg.height, msg.step // 4)[:, :msg.width]
        return np.clip(np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0) * 1000.0, 0, 65535).astype(np.uint16)
    raise ValueError('unsupported depth encoding: ' + msg.encoding)


def read(bag, wanted):
    import rosbag2_py
    import yaml
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    with open(os.path.join(bag, 'metadata.yaml')) as f:
        meta = yaml.safe_load(f)['rosbag2_bagfile_information']
    have = {t['topic_metadata']['name']: t['topic_metadata']['type'] for t in meta['topics_with_message_count']
            if t['message_count']}
    if DEPTH not in have:
        sys.exit('The recording has no %s: nothing to sample.' % DEPTH)
    topics = [t for t in (DEPTH, INFO, LABELS, LABELS_INFO, JPEG) if t in have]
    cls = {t: get_message(have[t]) for t in topics}
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id=meta.get('storage_identifier', 'mcap')),
                rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr'))
    reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
    picker, k, size, labels_k, t0 = Picker(wanted), None, None, None, None
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        t0 = t_ns if t0 is None else t0
        t = (t_ns - t0) * 1e-9
        if topic == DEPTH:
            if picker.want_depth(t):
                m = deserialize_message(data, cls[topic])
                picker.add_depth(t, depth_mm(m))
                size = (m.width, m.height)
                print('  depth picture %d of %d at %.1f s' % (len(picker.depth), len(wanted), t), flush=True)
        elif topic == INFO and k is None:
            m = deserialize_message(data, cls[topic])
            k = (m.k[0], m.k[4], m.k[2], m.k[5], m.width, m.height)
        elif topic == LABELS_INFO and labels_k is None:
            m = deserialize_message(data, cls[topic])
            labels_k = (m.k[0], m.k[4], m.k[2], m.k[5], m.width, m.height)
        elif topic == LABELS:
            def labels(data=data, c=cls[topic]):
                m = deserialize_message(data, c)
                return np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width].copy()
            picker.add_other('labels', t, labels)
        elif topic == JPEG:
            picker.add_other('jpeg', t, lambda data=data, c=cls[topic]: deserialize_message(data, c).data)
        if picker.done(t):
            break
    return picker, k, size, labels_k


def selftest():
    p = Picker(targets(100.0, 4, None))
    assert p.wanted == [12.5, 37.5, 62.5, 87.5]
    assert targets(100.0, 4, ['30', '10']) == [10.0, 30.0]
    for i in range(1000):                                  # 10 depth pictures a second, labels 4, colour 4
        t = i * 0.1
        if i % 3 == 0:
            p.add_other('labels', t - 0.01, lambda t=t: np.full((4, 6), int(t) % 200, np.uint8))
            p.add_other('jpeg', t + 0.02, lambda t=t: b'jpeg%05.1f' % t)
        if p.want_depth(t):
            p.add_depth(t, np.full((3, 5), i, np.uint16))
    assert [round(t, 1) for t, _ in p.depth] == [12.5, 37.5, 62.5, 87.5], [t for t, _ in p.depth]
    assert p.done(90.0) and not p.done(88.0)
    out = pack(p, (500.0, 500.0, 2.5, 1.5, 5, 3), (5, 3), None)
    assert out['depth'].shape == (4, 3, 5) and out['depth'][1, 0, 0] == 375 and out['labels'].shape == (4, 4, 6)
    assert np.all(out['labels_dt'] <= 0.16) and np.all(out['jpeg_dt'] <= 0.16), (out['labels_dt'], out['jpeg_dt'])
    assert bytes(out['jpeg_2']).startswith(b'jpeg') and out['labels_k'].tolist() == [0, 0, 0, 0]
    q = Picker([5.0])                                      # a recording with depth only
    q.add_depth(5.0, np.zeros((2, 2), np.uint16))
    o = pack(q, (1, 1, 0, 0, 2, 2), (2, 2), None)
    assert o['labels'].shape == (1, 1, 1) and o['labels'][0, 0, 0] == 255 and np.isnan(o['jpeg_dt'][0]) and 'jpeg_0' not in o

    class Msg:
        encoding, is_bigendian, height, width, step = '16UC1', False, 2, 3, 8
        data = np.array([[1, 2, 3, 9], [4, 5, 6, 9]], '<u2').tobytes()
    assert depth_mm(Msg).tolist() == [[1, 2, 3], [4, 5, 6]]
    Msg.encoding, Msg.step, Msg.data = '32FC1', 12, np.array([[0.5, np.nan, 2.0], [np.inf, 0.0, 70.0]], '<f4').tobytes()
    assert depth_mm(Msg).tolist() == [[500, 0, 2000], [0, 0, 65535]]
    print('SELF-TEST PASS')
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('recording', nargs='?')
    ap.add_argument('--count', type=int, default=40)
    ap.add_argument('--at', action='append', help='a time in seconds into the recording (repeat for several)')
    ap.add_argument('--out', default='')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.recording:
        ap.error('give a recording, or --selftest')
    bag = os.path.abspath(a.recording.rstrip('/'))
    if not os.path.exists(os.path.join(bag, 'metadata.yaml')):
        sys.exit('No recording at %s (a folder made by ros2 bag record).' % bag)
    import yaml
    with open(os.path.join(bag, 'metadata.yaml')) as f:
        duration = yaml.safe_load(f)['rosbag2_bagfile_information']['duration']['nanoseconds'] * 1e-9
    wanted = targets(duration, a.count, a.at)
    print('Taking %d depth pictures out of %s (%.0f s). Reading the recording once: a minute or two.'
          % (len(wanted), bag, duration), flush=True)
    picker, k, size, labels_k = read(bag, wanted)
    if not picker.depth:
        sys.exit('No depth picture found at the times asked for.')
    out = pack(picker, k if k is not None else (0, 0, 0, 0, 0, 0), size, labels_k)
    path = a.out or os.path.join(OUT_DIR, os.path.basename(bag) + '_depth_sample.npz')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **out)
    seen = float((out['depth'] > 0).mean()) * 100
    print('\nSAVED %s  (%.1f MB)' % (path, os.path.getsize(path) / 1e6))
    print('  %d depth pictures %d x %d, %.0f%% of their pixels with a reading' % (len(picker.depth), size[0], size[1], seen))
    print('  label pictures: %d, colour pictures: %d' % (int(np.isfinite(out['labels_dt']).sum()), int(np.isfinite(out['jpeg_dt']).sum())))
    if k is None:
        print('  LOOK: no %s in the recording: the lens values are missing.' % INFO)
    return 0


if __name__ == '__main__':
    sys.exit(main())
