#!/usr/bin/env python3
"""
imu_attitude.py - the car's pitch and roll, from the IMU.          (new in v38; publishes only)

    /imu/data        (gyro + accelerometer, in the IMU's own frame)   \\
    /odometry/local  (wheel speed)                                     }->  this node
    config/imu_plate.yaml (how the plate sits on the car, from imu_plate.py) /

    --> /car/pitch_deg   std_msgs/Float32   nose UP is positive (a ramp up reads +)
    --> /car/roll_deg    std_msgs/Float32   right side DOWN is positive
    --> /car/accel       geometry_msgs/Vector3Stamped   the car's own acceleration with gravity
                         taken off: x forward, y left (m/s2). Braking reads negative x.
    --> /imu/car         sensor_msgs/Imu, frame base_link: gyro and accelerometer turned into the
                         car's frame, with the tilt as its orientation (heading left at zero)
    all about 26 times a second.

What it is for: the slope the car is on (ramps), the car's nose dipping under braking (the depth
camera's view of the ground moves with it), and how hard the car really accelerates and corners.

How it works: the gyro says how the tilt changes, moment to moment. It is quick but drifts. The
accelerometer shows where "down" is, but only when the car is not speeding up, braking or
cornering, because it cannot tell those from gravity. So:
  - the tilt is carried forward with the gyro;
  - the car's own acceleration is worked out from the wheels (change of speed, and speed x turn
    rate in a corner) and taken off the accelerometer reading;
  - what is left is gravity, and the tilt is eased towards it: gently while driving (tau), firmly
    standing still (tau_still), and hardly at all while the car accelerates hard, while the
    reading is not the size of gravity (bumps), or while it suddenly points somewhere the gyro
    saw no turn towards (wheels slipping or locked, so the wheels' account is wrong).

It does not feed the filters and changes nothing about where the car thinks it is.
Until imu_plate.py has been run with --save, the plate counts as level and the readings carry
the plate's own tilt (a degree or two, constant).
"""
import math

DEG = math.pi / 180.0


def rot(yaw, pitch, roll):
    """car <- IMU rotation (rows), for a mount given as in SENSOR_MOUNTS."""
    cy, sy, cp, sp, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    return ((cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
            (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
            (-sp, cp * sr, cp * cr))


class Attitude:
    """Plain numbers only: this runs 104 times a second."""

    def __init__(self, mount_yaw=math.pi, plate_pitch=0.0, plate_roll=0.0, rest_g=9.81, tau=3.0, tau_still=0.3,
                 accel_trust=1.5, g_trust=0.6, jump_trust=0.06, smooth=0.3, lag=0.17,
                 lever=(0.080, 0.044)):
        self.r = rot(mount_yaw, plate_pitch, plate_roll)
        self.rest_g, self.tau, self.tau_still = rest_g, tau, tau_still
        self.accel_trust, self.g_trust, self.jump_trust, self.lever = accel_trust, g_trust, jump_trust, lever
        self.smooth, self.lag = smooth, lag
        self.late = None                                   # accelerometer and cornering term, held back by `lag`
        self.quiet_for = 0.0                               # seconds the car has looked parked
        self.age = self.doubt = 0.0                        # seconds running; seconds the reading has disagreed
        self.seen = self.slow = (0.0, 0.0, rest_g)         # the gravity reading, smoothed; and more slowly
        self.up = None                                     # which way is up, in the car's frame (unit vector)
        self.gyro = self.force = (0.0, 0.0, 0.0)
        self.own = (0.0, 0.0, 0.0)                         # the car's own acceleration, measured
        self.trust = 0.0

    def to_car(self, v):
        r = self.r
        return (r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
                r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
                r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2])

    def step(self, dt, gyro, accel, speed=0.0, wheel_accel=0.0, still=False):
        """One IMU reading (in the IMU's frame), with the wheel speed and its rate of change.
        still: the wheels are stopped (the filter checks for itself that nothing else moves)."""
        w, f = self.to_car(gyro), self.to_car(accel)
        self.gyro, self.force = w, f
        # gyro: a fixed direction, seen from a turning car, moves by -(w x direction)
        turn = lambda v: (v[0] - (w[1] * v[2] - w[2] * v[1]) * dt,
                          v[1] - (w[2] * v[0] - w[0] * v[2]) * dt,
                          v[2] - (w[0] * v[1] - w[1] * v[0]) * dt)
        # The wheels' account of the car's own acceleration arrives late (it is worked out from
        # changes of speed). The accelerometer and the cornering term are held back by the same
        # time, so the two cancel during a launch or a stop instead of leaving a kick at each end.
        b = min(1.0, dt / self.lag) if self.late is not None else 1.0
        cx, cy = -w[2] * w[2] * self.lever[0], speed * w[2] - w[2] * w[2] * self.lever[1]
        if self.late is None:
            self.late = (f[0], f[1], f[2], cx, cy)
        lx, ly, lz = turn(self.late[:3])
        self.late = (lx + b * (f[0] - lx), ly + b * (f[1] - ly), lz + b * (f[2] - lz),
                     self.late[3] + b * (cx - self.late[3]), self.late[4] + b * (cy - self.late[4]))
        ax, ay = wheel_accel + self.late[3], self.late[4]
        gx, gy, gz = self.late[0] - ax, self.late[1] - ay, self.late[2]     # what is left should be gravity
        if self.up is None:
            m = math.sqrt(gx * gx + gy * gy + gz * gz) or 1.0
            self.up, self.seen, self.slow = (gx / m, gy / m, gz / m), (gx, gy, gz), (gx, gy, gz)
        ux, uy, uz = turn(self.up)
        # the gravity reading is smoothed first (shaking averages out), turning with the car meanwhile
        sx, sy, sz = turn(self.seen)
        a = min(1.0, dt / self.smooth)
        sx, sy, sz = sx + a * (gx - sx), sy + a * (gy - sy), sz + a * (gz - sz)
        self.seen = (sx, sy, sz)
        mag = math.sqrt(sx * sx + sy * sy + sz * sz) or 1.0
        # ease the tilt towards it, by how far it can be believed
        ex, ey, ez = sx / mag - ux, sy / mag - uy, sz / mag - uz
        c = min(1.0, dt / 0.25)                            # is the reading still changing? (it trails off after a stop)
        self.slow = (self.slow[0] + c * (sx - self.slow[0]), self.slow[1] + c * (sy - self.slow[1]),
                     self.slow[2] + c * (sz - self.slow[2]))
        steady = max(abs(sx - self.slow[0]), abs(sy - self.slow[1]), abs(sz - self.slow[2])) < 0.04
        parked = (still and steady and abs(mag - self.rest_g) < 0.25 and ax * ax + ay * ay < 0.01 and
                  abs(w[0]) + abs(w[1]) + abs(w[2]) < 0.05)
        self.quiet_for = self.quiet_for + dt if parked else 0.0
        self.age += dt
        if self.quiet_for >= 0.5:                          # standing: the accelerometer is simply right
            self.trust, self.doubt = 1.0, 0.0
            k = min(1.0, dt / self.tau_still)
        elif self.age < 0.6:                               # just started: take the first half second as it comes
            self.trust = 1.0
            k = min(1.0, dt / 0.1)
        else:
            jump = (ex * ex + ey * ey + ez * ez) / (self.jump_trust * self.jump_trust)
            # A sudden disagreement is the wheels' account being wrong (slip): ignore it. One that
            # stays for seconds is the tilt itself being wrong: let it be corrected after all.
            self.doubt = self.doubt + dt if jump > 1.0 else (0.0 if jump < 0.25 else self.doubt)
            gate = max(math.exp(-jump), min(1.0, 0.03 + 0.3 * max(0.0, self.doubt - 2.0)))
            self.trust = (math.exp(-((mag - self.rest_g) / self.g_trust) ** 2) *
                          math.exp(-((ax * ax + ay * ay) / (self.accel_trust * self.accel_trust))) * gate)
            k = min(1.0, dt / self.tau * self.trust)
        ux, uy, uz = ux + k * ex, uy + k * ey, uz + k * ez
        n = math.sqrt(ux * ux + uy * uy + uz * uz) or 1.0
        self.up = (ux / n, uy / n, uz / n)
        g = self.rest_g
        self.own = (f[0] - g * self.up[0], f[1] - g * self.up[1], f[2] - g * self.up[2])

    @property
    def pitch_up(self):
        """Nose up, radians."""
        return math.asin(max(-1.0, min(1.0, self.up[0]))) if self.up else 0.0

    @property
    def roll_right(self):
        """Right side down, radians."""
        return math.atan2(self.up[1], self.up[2]) if self.up else 0.0

    def quaternion(self):
        """(x, y, z, w) for the tilt with heading zero, the usual ROS way (pitch + = nose down)."""
        p, r = -self.pitch_up, self.roll_right
        cp, sp, cr, sr = math.cos(p / 2), math.sin(p / 2), math.cos(r / 2), math.sin(r / 2)
        return (sr * cp, cr * sp, -sr * sp, cr * cp)


def main():
    import rclpy
    from geometry_msgs.msg import Vector3Stamped
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from sensor_msgs.msg import Imu
    from std_msgs.msg import Float32

    class ImuAttitude(Node):
        def __init__(self):
            super().__init__('imu_attitude')
            p = self.declare_parameter
            self.plate_source = str(p('plate_source', '').value)
            self.filter = Attitude(
                mount_yaw=float(p('mount_yaw', math.pi).value),
                plate_pitch=float(p('plate_pitch', 0.0).value), plate_roll=float(p('plate_roll', 0.0).value),
                rest_g=float(p('rest_g', 9.81).value), tau=float(p('tau', 3.0).value),
                tau_still=float(p('tau_still', 0.3).value), accel_trust=float(p('accel_trust', 1.5).value),
                g_trust=float(p('g_trust', 0.6).value), jump_trust=float(p('jump_trust', 0.06).value),
                smooth=float(p('smooth', 0.3).value), lag=float(p('wheel_lag', 0.17).value),
                lever=(float(p('lever_x', 0.080).value), float(p('lever_y', 0.044).value)))
            self.every = max(1, int(p('publish_every', 4).value))
            self.accel_tau = float(p('wheel_accel_tau', 0.15).value)
            self.speed, self.wheel_accel, self.odom_t = 0.0, 0.0, None
            self.last_t, self.count, self.told = None, 0, False
            self.pitch_pub = self.create_publisher(Float32, '/car/pitch_deg', 5)
            self.roll_pub = self.create_publisher(Float32, '/car/roll_deg', 5)
            self.accel_pub = self.create_publisher(Vector3Stamped, '/car/accel', 5)
            self.imu_pub = self.create_publisher(Imu, '/imu/car', 5)
            self.create_subscription(Odometry, p('odom_in', '/odometry/local').value, self.on_odom, 20)
            self.create_subscription(Imu, p('imu_in', '/imu/data').value, self.on_imu, 50)
            if self.plate_source:
                self.get_logger().info('Car pitch and roll on /car/pitch_deg, /car/roll_deg. Plate measured: %s.'
                                       % self.plate_source)
            else:
                self.get_logger().info('Car pitch and roll on /car/pitch_deg, /car/roll_deg. PLATE NOT MEASURED: '
                                       'readings carry the plate\'s own tilt until imu_plate.py --save has been run.')

        def on_odom(self, msg):
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            v = msg.twist.twist.linear.x
            if self.odom_t is not None and 0.0 < t - self.odom_t < 0.5:
                dt = t - self.odom_t
                self.wheel_accel += min(1.0, dt / self.accel_tau) * ((v - self.speed) / dt - self.wheel_accel)
            else:
                self.wheel_accel = 0.0
            self.speed, self.odom_t = v, t

        def on_imu(self, msg):
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            dt = t - self.last_t if self.last_t is not None else 0.0
            self.last_t = t
            if not 0.0 <= dt <= 0.2:
                dt = 0.0                                   # a gap or a clock step: do not carry the gyro across it
            g, a = msg.angular_velocity, msg.linear_acceleration
            f = self.filter
            still = abs(self.speed) < 0.02
            f.step(dt, (g.x, g.y, g.z), (a.x, a.y, a.z), self.speed, self.wheel_accel, still)
            self.count += 1
            if self.count == 312 and self.odom_t is None:
                self.get_logger().warn('No wheel speed on /odometry/local yet: the tilt will read wrong while the '
                                       'car speeds up, brakes or corners.')
            if self.count % self.every:
                return
            pitch, roll = f.pitch_up / DEG, f.roll_right / DEG
            self.pitch_pub.publish(Float32(data=float(pitch)))
            self.roll_pub.publish(Float32(data=float(roll)))
            own = Vector3Stamped()
            own.header.stamp, own.header.frame_id = msg.header.stamp, 'base_link'
            own.vector.x, own.vector.y, own.vector.z = f.own
            self.accel_pub.publish(own)
            out = Imu()
            out.header.stamp, out.header.frame_id = msg.header.stamp, 'base_link'
            q = f.quaternion()
            out.orientation.x, out.orientation.y, out.orientation.z, out.orientation.w = q
            out.orientation_covariance[0] = out.orientation_covariance[4] = (1.0 * DEG) ** 2
            out.orientation_covariance[8] = 1e6            # heading: not from here
            out.angular_velocity.x, out.angular_velocity.y, out.angular_velocity.z = f.gyro
            out.linear_acceleration.x, out.linear_acceleration.y, out.linear_acceleration.z = f.force
            out.angular_velocity_covariance = msg.angular_velocity_covariance
            out.linear_acceleration_covariance = msg.linear_acceleration_covariance
            self.imu_pub.publish(out)
            if not self.told and self.count >= 104:
                self.told = True
                self.get_logger().info('Car tilt now: pitch %+.1f deg (nose up +), roll %+.1f deg (right side down +).'
                                       % (pitch, roll))

    rclpy.init()
    node = ImuAttitude()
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
