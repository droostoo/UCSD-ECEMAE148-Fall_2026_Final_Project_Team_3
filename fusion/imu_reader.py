#!/usr/bin/env python3
"""
imu_reader.py - SparkFun LSM6DSO (gyroscope + accelerometer) -> /imu/data.

    LSM6DSO --I2C (Pi pins 1, 3, 5 and a ground)--> /dev/i2c-1, address 0x6b --> this node
        --> /imu/data          sensor_msgs/Imu, frame imu_link, about 104 messages a second
        --> /imu/temperature   sensor_msgs/Temperature, once a second
        --> /imu/zeroed        std_msgs/Bool, True once the gyro has been zeroed (kept for late
                               listeners; godspeed's startup countdown waits for it)

What it is for: the gyroscope measures how fast the car turns. The filters take the
turn rate from it instead of from the steering command, which is what made the heading
unreliable (godspeed.launch.py imu:=true).

How it works:
  - The chip makes 208 readings a second and stores them in its own buffer (FIFO).
    This node empties the buffer about 50 times a second, so no reading is lost or read
    twice, whatever the timing of this program does. If the buffer does not behave as
    expected the node says so and reads the chip directly instead.
  - Readings are averaged in pairs and published about 104 times a second.
  - GYRO ZERO. A still gyro does not read exactly zero (this board: about +0.2 deg/s on
    the turning axis; the datasheet allows 1), and the zero moves with temperature. The
    node measures it whenever the car is still: wheels stopped (from /odom) and both
    sensors quiet for still_time seconds. The zero is then the average of that time.
    Until the first zero it publishes with the factory zero and says so.
  - Bus errors are counted and reported, and the node reconnects by itself.

Check mode - no ROS, nothing published; stop the launch first (one reader at a time):
    python3 imu_reader.py --check [seconds]
prints, once a second, how many readings arrived, the zero and the turn rate.

Normal use (from godspeed.launch.py imu:=true, which reads config/fusion.yaml):
    python3 imu_reader.py --ros-args -r __node:=imu_reader --params-file config/fusion.yaml

Chip settings: gyro +-2000 deg/s (70 mdps per step), accelerometer +-8 g (0.244 mg per
step), both at 208 Hz. Measured on the car, 2 Dec 2026: chip side up (flat reads +1.03 g
on z), left turns read positive, the chip's x axis points BACKWARD (lifting the front
reads negative x). The mount in fusion.launch.py (SENSOR_MOUNTS['imu']) says the same.
"""
import fcntl
import math
import os
import struct
import sys
import time
from collections import deque

I2C_SLAVE = 0x0703

# --- LSM6DSO registers (datasheet DS12140) ---
FIFO_CTRL3, FIFO_CTRL4 = 0x09, 0x0A
WHO_AM_I, WHO_AM_I_VALUE = 0x0F, 0x6C
CTRL1_XL, CTRL2_G, CTRL3_C = 0x10, 0x11, 0x12
STATUS_REG = 0x1E
OUT_TEMP_L, OUTX_L_G = 0x20, 0x22
FIFO_STATUS1 = 0x3A
FIFO_DATA_OUT_TAG = 0x78
TAG_GYRO, TAG_ACCEL = 0x01, 0x02

ODR_BITS = {104: 0x4, 208: 0x5, 416: 0x6}
GYRO_FS = {250: (0x0, 0.00875), 500: (0x1, 0.0175), 1000: (0x2, 0.035), 2000: (0x3, 0.070)}  # bits, dps/step
ACCEL_FS = {2: (0x0, 0.000061), 4: (0x2, 0.000122), 8: (0x3, 0.000244), 16: (0x1, 0.000488)}  # bits, g/step
G = 9.80665
DEG = math.pi / 180.0


class I2CDevice:
    """One chip on a Linux I2C bus, with nothing but the standard library."""

    def __init__(self, bus, address):
        self.fd = os.open(bus, os.O_RDWR)
        fcntl.ioctl(self.fd, I2C_SLAVE, address)

    def write(self, reg, value):
        os.write(self.fd, bytes([reg, value]))

    def read(self, reg, n):
        os.write(self.fd, bytes([reg]))
        return os.read(self.fd, n)

    def close(self):
        try:
            os.close(self.fd)
        except OSError:
            pass


class LSM6DSO:
    """Set the chip up and hand back readings as (kind, (x, y, z)) in rad/s and m/s^2."""

    def __init__(self, dev, odr_hz=208, gyro_fs_dps=2000, accel_fs_g=8, use_fifo=True):
        if odr_hz not in ODR_BITS or gyro_fs_dps not in GYRO_FS or accel_fs_g not in ACCEL_FS:
            raise ValueError('odr_hz must be one of %s, gyro_fs_dps one of %s, accel_fs_g one of %s'
                             % (sorted(ODR_BITS), sorted(GYRO_FS), sorted(ACCEL_FS)))
        self.dev = dev
        self.odr = odr_hz
        self.fifo = use_fifo
        self.gyro_bits, gyro_step = GYRO_FS[gyro_fs_dps]
        self.accel_bits, accel_step = ACCEL_FS[accel_fs_g]
        self.gyro_scale = gyro_step * DEG          # rad/s per step
        self.accel_scale = accel_step * G          # m/s^2 per step
        self.overruns = 0
        self.other_tags = 0

    def configure(self):
        who = self.dev.read(WHO_AM_I, 1)[0]
        if who != WHO_AM_I_VALUE:
            raise OSError('chip answers 0x%02x, an LSM6DSO answers 0x6c' % who)
        self.dev.write(CTRL3_C, 0x01)              # software reset: every setting back to default
        time.sleep(0.05)
        self.dev.write(CTRL3_C, 0x44)              # readings change only between reads; address counts up
        odr = ODR_BITS[self.odr]
        self.dev.write(CTRL1_XL, (odr << 4) | (self.accel_bits << 2))
        self.dev.write(CTRL2_G, (odr << 4) | (self.gyro_bits << 2))
        time.sleep(0.15)                           # the gyro needs about 70 ms before its readings are valid
        self.dev.write(FIFO_CTRL4, 0x00)           # buffer off, which also empties it
        if self.fifo:
            self.dev.write(FIFO_CTRL3, (odr << 4) | odr)   # store gyro and accelerometer at the full rate
            self.dev.write(FIFO_CTRL4, 0x06)       # continuous: when full, the oldest reading is dropped

    def set_fifo(self, on):
        self.fifo = on
        self.configure()

    def temperature(self):
        return 25.0 + struct.unpack('<h', self.dev.read(OUT_TEMP_L, 2))[0] / 256.0

    def read(self):
        """Every reading that has arrived since the last call, oldest first."""
        return self._read_fifo() if self.fifo else self._read_direct()

    def _read_fifo(self):
        s1, s2 = self.dev.read(FIFO_STATUS1, 2)
        if s2 & 0x40:
            self.overruns += 1
        out = []
        for _ in range(s1 | ((s2 & 0x03) << 8)):
            word = self.dev.read(FIFO_DATA_OUT_TAG, 7)
            tag = word[0] >> 3
            x, y, z = struct.unpack('<3h', word[1:])
            if tag == TAG_GYRO:
                out.append(('gyro', (x * self.gyro_scale, y * self.gyro_scale, z * self.gyro_scale)))
            elif tag == TAG_ACCEL:
                out.append(('accel', (x * self.accel_scale, y * self.accel_scale, z * self.accel_scale)))
            else:
                self.other_tags += 1
        return out

    def _read_direct(self):
        if not self.dev.read(STATUS_REG, 1)[0] & 0x02:      # no new gyro reading yet
            return []
        gx, gy, gz, ax, ay, az = struct.unpack('<6h', self.dev.read(OUTX_L_G, 12))
        return [('accel', (ax * self.accel_scale, ay * self.accel_scale, az * self.accel_scale)),
                ('gyro', (gx * self.gyro_scale, gy * self.gyro_scale, gz * self.gyro_scale))]


def fifo_looks_right(gyro_count, accel_count, other_count, seconds, odr):
    """True if the buffer delivered about odr gyro and odr accelerometer readings a second."""
    if seconds <= 0:
        return False
    low, high = 0.8 * odr, 1.2 * odr
    return (low <= gyro_count / seconds <= high and low <= accel_count / seconds <= high
            and other_count <= 0.05 * (gyro_count + accel_count))


def motor_is_stopped(vx, gain, offset, stopped_erpm):
    """Same rule as fusion_helpers.py: vesc_to_odom reports vx = (erpm - offset) / gain."""
    return abs(vx * gain + offset) < stopped_erpm


def spread(values):
    """Standard deviation of each of the three columns."""
    n = len(values)
    out = []
    for i in range(3):
        mean = sum(v[i] for v in values) / n
        out.append(math.sqrt(sum((v[i] - mean) ** 2 for v in values) / n))
    return out


def mean3(values):
    n = len(values)
    return tuple(sum(v[i] for v in values) / n for i in range(3))


class GyroZero:
    """Measures the gyro's zero whenever the car is still.

    Still = the wheels are stopped (if known) and, over the last still_time seconds,
    neither the gyro nor the accelerometer moved more than their noise.
    """

    def __init__(self, rate, still_time=2.0, still_gyro_std=0.2 * DEG, still_accel_std=0.25,
                 max_zero=3.0 * DEG):
        # rate = readings per second as fed to add() (after any averaging)
        self.n = max(8, int(round(still_time * rate)))
        self.gyro = deque(maxlen=self.n)
        self.accel = deque(maxlen=self.n)
        self.still_gyro_std = still_gyro_std
        self.still_accel_std = still_accel_std
        self.max_zero = max_zero
        self.zero = (0.0, 0.0, 0.0)
        self.have_zero = False
        self.count = 0            # how many times the zero was measured
        self.refused = 0          # still, but the reading was too far from zero to be a zero
        self.since_check = 0

    def add(self, gyro, accel, wheels_stopped=True):
        """Feed one raw reading. Returns True when a new zero was just taken."""
        if not wheels_stopped:
            self.gyro.clear()
            self.accel.clear()
            return False
        self.gyro.append(gyro)
        self.accel.append(accel)
        self.since_check += 1
        if len(self.gyro) < self.n or self.since_check < self.n // 4:
            return False                          # check four times per still_time, not every reading
        self.since_check = 0
        if max(spread(self.gyro)) > self.still_gyro_std or max(spread(self.accel)) > self.still_accel_std:
            return False
        zero = mean3(self.gyro)
        if max(abs(z) for z in zero) > self.max_zero:
            self.refused += 1                     # e.g. sitting on something that turns steadily
            return False
        self.zero = zero
        self.have_zero = True
        self.count += 1
        return True

    def corrected(self, gyro):
        return tuple(g - z for g, z in zip(gyro, self.zero))


class Pairer:
    """Turns the stream of gyro and accelerometer readings into averaged pairs.

    Each output is (gyro, accel, age): the average of average_n gyro readings, the
    average of the accelerometer readings that came with them, and how many gyro
    readings ago (counted from the newest in this batch) the middle of it was taken.
    """

    def __init__(self, average_n=2):
        self.average_n = max(1, int(average_n))
        self.gyros = []
        self.accels = []
        self.last_accel = None

    def feed(self, readings):
        total_gyro = sum(1 for kind, _ in readings if kind == 'gyro')
        out, seen = [], 0
        for kind, value in readings:
            if kind == 'accel':
                self.accels.append(value)
                self.last_accel = value
                continue
            seen += 1
            self.gyros.append(value)
            if len(self.gyros) < self.average_n:
                continue
            accel = mean3(self.accels) if self.accels else self.last_accel
            if accel is not None:
                age = (total_gyro - seen) + (self.average_n - 1) / 2.0
                out.append((mean3(self.gyros), accel, age))
            self.gyros, self.accels = [], []
        return out


LOCK_FILE = '/tmp/lsm6dso_reader.lock'
_lock_handle = None


def only_reader():
    """Refuse to start while another program is reading the IMU.

    Two readers take turns emptying the chip's buffer and each gets nonsense (seen on
    2 Dec: tilt readings of hundreds of degrees while the launch was still running).
    The lock is released by itself when this program ends.
    """
    global _lock_handle
    if _lock_handle is not None:
        return
    handle = open(LOCK_FILE, 'w')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise OSError('another program is already reading the IMU (is the launch still running?)')
    _lock_handle = handle


def open_chip(bus, address, odr, gyro_fs, accel_fs, use_fifo):
    only_reader()
    chip = LSM6DSO(I2CDevice(bus, address), odr, gyro_fs, accel_fs, use_fifo)
    chip.configure()
    return chip


# ----------------------------------------------------------------------------
# check mode: no ROS
# ----------------------------------------------------------------------------
def check(seconds, bus='/dev/i2c-1', address=0x6b, odr=208):
    try:
        chip = open_chip(bus, address, odr, 2000, 8, True)
    except OSError as e:
        print(f'Cannot use the IMU on {bus} at 0x{address:02x}: {e}')
        print('Is the launch still running? Only one program can read the IMU at a time.')
        return 1
    zero, pairer = GyroZero(odr), Pairer(1)
    print(f'LSM6DSO found. Reading for {seconds:.0f} s. Leave the car still for the first 3 s, '
          'then turn it by hand if you like.')
    print('  gyro/s accel/s other | zero z deg/s | turn rate deg/s |  yaw deg | accel x     y     z  g | temp C')
    start = last = time.monotonic()
    counts = {'gyro': 0, 'accel': 0}
    total = {'gyro': 0, 'accel': 0}
    other_before = 0
    yaw, errors, decided = 0.0, 0, False
    gz, acc = 0.0, (0.0, 0.0, 0.0)
    last_reading = start
    try:
        while time.monotonic() - start < seconds:
            time.sleep(0.02 if chip.fifo else 0.004)
            try:
                readings = chip.read()
            except OSError:
                errors += 1
                continue
            for kind, _ in readings:
                counts[kind] += 1
                total[kind] += 1
            for gyro, accel, _ in pairer.feed(readings):
                zero.add(gyro, accel)
                gz = zero.corrected(gyro)[2] / DEG
                acc = accel
                step = 1.0 / odr if chip.fifo else time.monotonic() - last_reading
                last_reading = time.monotonic()
                if zero.have_zero:
                    yaw += gz * step
            now = time.monotonic()
            if now - last >= 1.0:
                state = '%+.3f' % (zero.zero[2] / DEG) if zero.have_zero else 'not yet'
                print('  %6d %7d %5d | %12s | %+15.2f | %+8.1f | %+7.2f %+5.2f %+5.2f    | %.1f'
                      % (counts['gyro'], counts['accel'], chip.other_tags - other_before, state, gz, yaw,
                         acc[0] / G, acc[1] / G, acc[2] / G, chip.temperature()))
                counts = {'gyro': 0, 'accel': 0}
                other_before = chip.other_tags
                last = now
                if not decided and chip.fifo and now - start >= 2.0:
                    decided = True
                    if not fifo_looks_right(total['gyro'], total['accel'], chip.other_tags, now - start, odr):
                        print("The chip's buffer is not delivering what it should; reading the chip directly instead.")
                        chip.set_fifo(False)
    except KeyboardInterrupt:
        pass
    took = time.monotonic() - start
    print(f"\nMode: {'buffer (FIFO)' if chip.fifo else 'direct reads'}.  "
          f"Average {total['gyro'] / took:.0f} gyro and {total['accel'] / took:.0f} accelerometer readings a second "
          f"(the chip is set to {odr}).")
    print(f'Bus errors: {errors}.  Buffer overruns: {chip.overruns}.  Zero measured {zero.count} times'
          + (f', last z {zero.zero[2] / DEG:+.3f} deg/s.' if zero.have_zero else ' (the car was never still for 2 s).'))
    return 0


# ----------------------------------------------------------------------------
# ROS node
# ----------------------------------------------------------------------------
def main():
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.time import Time
    from sensor_msgs.msg import Imu, Temperature
    from std_msgs.msg import Bool

    class ImuReader(Node):
        def __init__(self):
            super().__init__('imu_reader')
            p = self.declare_parameter
            self.bus = p('bus', '/dev/i2c-1').value
            self.address = p('address', 107).value   # 107 = 0x6b
            self.odr = p('odr_hz', 208).value
            self.gyro_fs = p('gyro_fs_dps', 2000).value
            self.accel_fs = p('accel_fs_g', 8).value
            self.use_fifo = p('use_fifo', True).value
            self.average_n = p('average_n', 2).value
            self.frame_id = p('frame_id', 'imu_link').value
            self.gyro_var = (p('gyro_std_dps', 0.3).value * DEG) ** 2
            self.unzeroed_var = (p('unzeroed_gyro_std_dps', 1.5).value * DEG) ** 2
            self.accel_var = p('accel_std', 0.5).value ** 2
            self.erpm_gain = p('speed_to_erpm_gain', 4179.23).value
            self.erpm_offset = p('speed_to_erpm_offset', 256.33).value
            self.stopped_erpm = p('stopped_erpm', 150.0).value
            self.zero = GyroZero(self.odr / max(1, self.average_n),
                                 p('still_time', 2.0).value,
                                 p('still_gyro_std_dps', 0.2).value * DEG,
                                 p('still_accel_std', 0.25).value,
                                 p('max_zero_dps', 3.0).value * DEG)
            self.pairer = Pairer(self.average_n)

            self.pub = self.create_publisher(Imu, p('topic', '/imu/data').value, 50)
            self.temp_pub = self.create_publisher(Temperature, p('temperature_topic', '/imu/temperature').value, 5)
            self.zeroed_pub = self.create_publisher(
                Bool, p('zeroed_topic', '/imu/zeroed').value,
                QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.TRANSIENT_LOCAL))
            self.zeroed_pub.publish(Bool(data=False))
            self.create_subscription(Odometry, p('odom_in', '/odom').value, self.on_odom, 20)

            self.chip = None
            self.wheels_stopped = True        # until /odom says otherwise
            self.last_odom = None
            self.last_stamp_ns = 0
            self.errors = self.errors_reported = 0
            self.fail_streak = 0
            self.next_open = 0.0
            self.started = time.monotonic()
            self.fifo_checked = False
            self.total = {'gyro': 0, 'accel': 0}
            self.published = 0
            self.temperature = float('nan')
            self.zero_temperature = None
            self.told_unzeroed = False

            self.poll_timer = self.create_timer(self.poll_period(self.use_fifo), self.poll)
            self.create_timer(1.0, self.every_second)
            self.create_timer(10.0, self.report)
            self.connect()

        def poll_period(self, fifo):
            # buffer: 50 collections a second is plenty. Direct: look a little more often than readings are made
            return 0.02 if fifo else 1.0 / (1.25 * self.odr)

        # --- chip ---
        def connect(self):
            self.next_open = time.monotonic() + 1.0
            try:
                self.chip = open_chip(self.bus, self.address, self.odr, self.gyro_fs, self.accel_fs, self.use_fifo)
            except (OSError, ValueError) as e:
                self.chip = None
                self.get_logger().error(f'IMU not available on {self.bus} at 0x{self.address:02x}: {e}. Trying again.',
                                        throttle_duration_sec=10.0)
                return
            self.fail_streak = 0
            self.started = time.monotonic()
            self.fifo_checked = not self.chip.fifo
            self.total = {'gyro': 0, 'accel': 0}
            self.get_logger().info(
                f'LSM6DSO ready: {self.odr} readings/s, gyro +-{self.gyro_fs} deg/s, accelerometer +-{self.accel_fs} g, '
                f"{'buffer (FIFO)' if self.chip.fifo else 'direct reads'}. "
                'Keep the car still for 2 s so the gyro can be zeroed.')

        def on_odom(self, msg):
            self.last_odom = time.monotonic()
            self.wheels_stopped = motor_is_stopped(msg.twist.twist.linear.x, self.erpm_gain,
                                                   self.erpm_offset, self.stopped_erpm)

        def poll(self):
            if self.chip is None:
                if time.monotonic() >= self.next_open:
                    self.connect()
                return
            try:
                readings = self.chip.read()
            except OSError:
                self.errors += 1
                self.fail_streak += 1
                if self.fail_streak >= 25:        # half a second of nothing but errors: start again
                    self.get_logger().error('IMU stopped answering. Reconnecting.')
                    self.chip.dev.close()
                    self.chip = None
                return
            self.fail_streak = 0
            now_ns = self.get_clock().now().nanoseconds
            for kind, _ in readings:
                self.total[kind] += 1
            # /odom silent for a second (motors off): treat the wheels as stopped and let the sensors decide
            if self.last_odom is not None and time.monotonic() - self.last_odom > 1.0:
                self.wheels_stopped = True
            for gyro, accel, age in self.pairer.feed(readings):
                if self.zero.add(gyro, accel, self.wheels_stopped):
                    self.on_new_zero()
                self.publish(self.zero.corrected(gyro), accel, now_ns - int(age / self.odr * 1e9))
            self.check_fifo()

        def check_fifo(self):
            if self.fifo_checked or time.monotonic() - self.started < 2.0:
                return
            self.fifo_checked = True
            took = time.monotonic() - self.started
            if fifo_looks_right(self.total['gyro'], self.total['accel'], self.chip.other_tags, took, self.odr):
                return
            self.get_logger().warn(
                "The chip's buffer delivered %.0f gyro and %.0f accelerometer readings a second instead of %d. "
                'Reading the chip directly instead (a few readings may be missed; the turn rate stays right).'
                % (self.total['gyro'] / took, self.total['accel'] / took, self.odr))
            self.use_fifo = False                  # also after a reconnect
            self.poll_timer.cancel()
            self.poll_timer = self.create_timer(self.poll_period(False), self.poll)
            try:
                self.chip.set_fifo(False)
            except OSError:
                self.errors += 1

        def on_new_zero(self):
            z = [v / DEG for v in self.zero.zero]
            first = self.zero.count == 1
            if first:
                self.zeroed_pub.publish(Bool(data=True))
            moved = self.zero_temperature is None or abs(self.temperature - self.zero_temperature) >= 2.0
            if first or moved:
                self.zero_temperature = self.temperature
                self.get_logger().info(
                    ('Gyro zeroed' if first else 'Gyro zero updated')
                    + f': x {z[0]:+.3f}  y {z[1]:+.3f}  z {z[2]:+.3f} deg/s at {self.temperature:.1f} C.')

        def publish(self, gyro, accel, stamp_ns):
            step = int(self.average_n / self.odr * 1e9)
            if stamp_ns <= self.last_stamp_ns:                 # never go backwards in time
                stamp_ns = self.last_stamp_ns + step // 2
            self.last_stamp_ns = stamp_ns
            m = Imu()
            m.header.stamp = Time(nanoseconds=stamp_ns).to_msg()
            m.header.frame_id = self.frame_id
            m.orientation_covariance[0] = -1.0                 # no orientation from this sensor
            m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = gyro
            m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = accel
            gv = self.gyro_var if self.zero.have_zero else self.unzeroed_var
            for i in (0, 4, 8):
                m.angular_velocity_covariance[i] = gv
                m.linear_acceleration_covariance[i] = self.accel_var
            self.pub.publish(m)
            self.published += 1

        def every_second(self):
            if self.chip is None:
                return
            try:
                self.temperature = self.chip.temperature()
            except OSError:
                self.errors += 1
                return
            t = Temperature()
            t.header.stamp = self.get_clock().now().to_msg()
            t.header.frame_id = self.frame_id
            t.temperature = self.temperature
            self.temp_pub.publish(t)
            if not self.zero.have_zero and not self.told_unzeroed and time.monotonic() - self.started > 5.0:
                self.told_unzeroed = True
                self.get_logger().warn('Gyro not zeroed yet: the car has not been still for 2 s. '
                                       'Using the factory zero until it is (up to 1 deg/s off).')

        def report(self):
            if self.chip is None:
                return
            new = self.errors - self.errors_reported
            self.errors_reported = self.errors
            if new:
                self.get_logger().warn(f'{new} I2C errors in the last 10 s ({self.errors} since start). '
                                       'If this keeps happening, check the four wires and keep them away from the battery leads.')
            if self.chip.overruns:
                self.get_logger().warn(f"The chip's buffer overflowed {self.chip.overruns} times: readings were lost.",
                                       throttle_duration_sec=60.0)
            if self.zero.refused:
                self.get_logger().warn('The car looked still but the gyro read more than the largest believable zero; '
                                       'the zero was left alone.', throttle_duration_sec=60.0)

    rclpy.init()
    node = ImuReader()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    if '--check' in sys.argv:
        rest = [a for a in sys.argv[1:] if a != '--check']
        sys.exit(check(float(rest[0]) if rest else 20.0))
    main()
