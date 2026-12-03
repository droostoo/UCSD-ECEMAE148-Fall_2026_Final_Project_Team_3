#!/usr/bin/env python3
"""
fusion_helpers.py - two small jobs robot_localization can't do by itself.

1. Odometry covariance
   vesc_to_odom publishes /odom with all-zero covariances, which tells the EKF
   "this is perfect" and breaks the filter. This republishes it on
   /odom/with_cov with realistic uncertainties.

2. GPS course -> heading
   The car has no compass, so the only absolute heading is the direction the
   GPS says it is travelling. When the car is moving fast enough and roughly
   straight, this turns /vel (from nmea_navsat_driver) into a heading
   measurement on /gps/heading (sensor_msgs/Imu, orientation yaw only).
   Heading convention is ROS standard (REP-103): 0 = facing east,
   +pi/2 = facing north, counter-clockwise positive.

3. Standstill correction
   The speed calibration has an offset, so with the motor stopped vesc_to_odom
   reports (0 - offset) / gain = about -0.06 m/s instead of 0, and the position
   creeps backwards. When the motor is stopped this reports exactly zero speed
   and zero turn rate, with a tight uncertainty so the filter holds still.

4. IMU fallback (with imu:=true)
   While the gyroscope is sending (/imu/data), the wheels' turn rate is passed on as very
   uncertain, so the filters take turning from the gyroscope. If /imu/data stops for
   imu_timeout_s (unplugged, reader stopped), the wheels' turn rate gets its normal
   uncertainty back, so the filters turn with the steering again instead of hardly at all.

5. Wake-up for /odom
   vesc_to_odom publishes nothing until it has seen one steering command.
   Until /odom arrives, this sends the steering-centre position once a second.
   It moves only the steering servo, never the motor.

Run (normally from fusion.launch.py):
    python3 fusion_helpers.py --ros-args -r __node:=fusion_helpers
"""
import math
import time

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TwistStamped
from sensor_msgs.msg import Imu, NavSatFix
from std_msgs.msg import Float64

BIG = 1e6  # "don't use this value" variance


# ---------- pure functions (unit-tested without ROS) ----------

def course_to_yaw(v_east: float, v_north: float) -> float:
    """ENU velocity -> heading (REP-103: 0 = east, CCW positive)."""
    return math.atan2(v_north, v_east)


def yaw_to_quaternion(yaw: float):
    """(x, y, z, w) for a pure rotation about z."""
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


def heading_is_trustworthy(speed: float, yaw_rate: float,
                           min_speed: float, max_yaw_rate: float) -> bool:
    """GPS course only means 'heading' when moving fast enough and nearly straight."""
    return (math.isfinite(speed) and speed >= min_speed
            and abs(yaw_rate) <= max_yaw_rate)


def heading_std(speed: float, std_at_1ms: float, min_std: float) -> float:
    """GPS course gets sharper the faster you go: ~1/speed, with a floor."""
    return max(min_std, std_at_1ms / max(speed, 1e-3))


def motor_is_stopped(vx: float, gain: float, offset: float, stopped_erpm: float) -> bool:
    """True when the motor speed behind an odometry reading is (near) zero.

    vesc_to_odom computes vx = (erpm - offset) / gain, so erpm = vx * gain + offset.
    """
    return abs(vx * gain + offset) < stopped_erpm


def driving_forward(wheel_vx: float, min_speed: float) -> bool:
    """The wheels agree the car is going forwards (at least half the GPS speed gate)."""
    return wheel_vx >= 0.5 * min_speed


def fix_with_accuracy(covariance, xy_std: float):
    """NavSatFix position covariance with the horizontal accuracy set to xy_std metres.

    Returns (covariance list, covariance type). xy_std <= 0 keeps what the driver sent."""
    if xy_std <= 0:
        return list(covariance), None
    c = list(covariance)
    c[0] = c[4] = xy_std ** 2
    c[1] = c[3] = 0.0
    c[8] = max(c[8], (3.0 * xy_std) ** 2)
    return c, 2          # COVARIANCE_TYPE_DIAGONAL_KNOWN


WHEELBASE = 0.317     # m, as in vesc_odom.yaml


def correct_wheels(vx, yaw_rate, scale_left, scale_right, yaw_trim_per_m, speed_scale, curve=0.0):
    """Wheel speed and turn rate -> corrected (speed, turn rate).

    The steering under-counts turns by a different amount on each side. Which side
    the wheels are steered to is the sign of yaw_rate * vx (reversing with the wheels
    to the left turns the car the other way round). `curve` lets the factor grow with
    steering angle: factor = side factor + curve * tan(steering angle)^2."""
    scale = scale_left if yaw_rate * vx > 0 else scale_right
    if curve and abs(vx) > 0.05:
        scale += curve * (WHEELBASE * yaw_rate / vx) ** 2
    return speed_scale * vx, scale * yaw_rate + yaw_trim_per_m * vx


# ---------- ROS node ----------

class FusionHelpers(Node):
    def __init__(self):
        super().__init__('fusion_helpers')
        p = self.declare_parameter
        # topics
        self.odom_in = p('odom_in', '/odom').value
        self.odom_out = p('odom_out', '/odom/with_cov').value
        self.vel_in = p('vel_in', '/vel').value
        self.heading_out = p('heading_out', '/gps/heading').value
        self.heading_frame = p('heading_frame', 'base_link').value
        # odometry uncertainty (standard deviations)
        self.vx_std = p('odom_vx_std', 0.10).value          # m/s
        self.vy_std = p('odom_vy_std', 0.05).value          # m/s (car can't slide sideways)
        self.yawrate_std = p('odom_yawrate_std', 0.10).value  # rad/s
        # With the IMU in use the gyroscope gives the turn rate; the wheels' turn rate is
        # passed on as very uncertain, so it only counts if the IMU stops.
        self.use_imu = bool(p('use_imu', False).value)
        self.yawrate_std_with_imu = p('odom_yawrate_std_with_imu', 1.0).value  # rad/s
        self.imu_timeout = float(p('imu_timeout_s', 0.5).value)               # s
        self.last_imu = None          # time.monotonic() of the last /imu/data message
        self.imu_alive_said = None
        self.stopped_std = p('odom_stopped_std', 0.01).value  # m/s and rad/s when stopped
        # standstill correction (same numbers as vesc_odom.yaml)
        self.erpm_gain = p('speed_to_erpm_gain', 4179.23).value
        self.erpm_offset = p('speed_to_erpm_offset', 256.33).value
        self.stopped_erpm = p('stopped_erpm', 150.0).value
        # wake-up for /odom
        self.auto_centre = p('auto_centre_steering', True).value
        self.servo_centre = p('steering_centre_servo', 0.5112).value
        self.servo_topic = p('servo_topic', '/commands/servo/position').value
        # GPS-heading gating and uncertainty
        self.min_speed = p('heading_min_speed', 1.0).value          # m/s
        self.max_yaw_rate = p('heading_max_yaw_rate', 0.15).value   # rad/s
        self.std_at_1ms = math.radians(p('heading_std_deg_at_1ms', 5.0).value)
        self.min_std = math.radians(p('heading_min_std_deg', 2.0).value)

        # Wheel model correction (from fit_wheels.py). 1.0 / 0.0 / 1.0 = unchanged.
        #   turn rate = yaw_rate_scale * wheel turn rate + yaw_trim_per_m * wheel speed
        #   speed     = speed_scale * wheel speed
        self.yaw_rate_scale = float(p('yaw_rate_scale', 1.0).value)
        self.yaw_trim_per_m = float(p('yaw_trim_per_m', 0.0).value)
        self.speed_scale = float(p('speed_scale', 1.0).value)
        # The measured wheel model (wheel_model_* in config/fusion.yaml) is used unless
        # use_wheel_model is false (godspeed: wheel_model:=false) or explicit values
        # were given above (replays do that).
        self.use_wheel_model = bool(p('use_wheel_model', True).value)
        measured = (float(p('wheel_model_yaw_rate_scale_left', 1.018).value),
                    float(p('wheel_model_yaw_rate_scale_right', 1.070).value),
                    float(p('wheel_model_yaw_trim_per_m', 0.0).value),
                    float(p('wheel_model_speed_scale', 1.046).value))
        curve = float(p('wheel_model_yaw_rate_curve', 0.6).value)
        self.curve = 0.0
        explicit = (self.yaw_rate_scale, self.yaw_trim_per_m, self.speed_scale) != (1.0, 0.0, 1.0)
        self.scale_left = self.scale_right = self.yaw_rate_scale
        if self.use_wheel_model and not explicit:
            self.scale_left, self.scale_right, self.yaw_trim_per_m, self.speed_scale = measured
            self.curve = curve
        self.wheel_model_on = (self.scale_left, self.scale_right, self.yaw_trim_per_m,
                               self.speed_scale, self.curve) != (1.0, 1.0, 0.0, 1.0, 0.0)
        self.last_yaw_rate = 0.0
        self.last_vx = 0.0
        # GPS position: pass /fix on with a realistic accuracy (the driver claims ~0.1 m)
        self.fix_in = p('fix_in', '/fix').value
        self.fix_out = p('fix_out', '/gps/fix_cov').value
        self.gps_xy_std = float(p('gps_xy_std', 1.0).value)       # m; 0 = keep the driver's value
        self.fixes_sent = 0
        self.headings_sent = 0
        self.odom_seen = False
        self.centre_sent = 0

        self.odom_pub = self.create_publisher(Odometry, self.odom_out, 10)
        self.heading_pub = self.create_publisher(Imu, self.heading_out, 10)
        self.create_subscription(Odometry, self.odom_in, self.on_odom, 20)
        self.create_subscription(TwistStamped, self.vel_in, self.on_vel, 10)
        self.fix_pub = self.create_publisher(NavSatFix, self.fix_out, 10)
        self.create_subscription(NavSatFix, self.fix_in, self.on_fix, 10)
        self.servo_pub = self.create_publisher(Float64, self.servo_topic, 1)
        self.create_timer(1.0, self.wake_odom)
        if self.use_imu:
            self.create_subscription(Imu, p('imu_in', '/imu/data').value, self.on_imu, 20)
            self.create_timer(0.5, self.report_imu)
        self.get_logger().info(
            f'odom {self.odom_in} -> {self.odom_out}; '
            f'GPS course {self.vel_in} -> {self.heading_out} '
            f'(when speed >= {self.min_speed} m/s and |yaw rate| <= {self.max_yaw_rate} rad/s)')
        if self.use_imu:
            self.get_logger().info(
                f'IMU in use: turn rate comes from the gyroscope while it sends. The wheels\' turn rate is '
                f'passed on with an uncertainty of {self.yawrate_std_with_imu} rad/s then, and gets its '
                f'normal {self.yawrate_std} rad/s back if /imu/data stops for {self.imu_timeout} s.')
        if self.wheel_model_on:
            self.get_logger().info(
                f'Wheel model: left turns x{self.scale_left:.3f}, right turns x{self.scale_right:.3f}, '
                f'trim {self.yaw_trim_per_m:+.4f} rad/m, curve {self.curve:+.3f}, distance x{self.speed_scale:.3f}')
        else:
            self.get_logger().warn('Wheel model OFF: raw wheel odometry (wheel_model:=false).')

    def on_imu(self, msg):
        self.last_imu = time.monotonic()

    def imu_alive(self):
        return (self.use_imu and self.last_imu is not None
                and time.monotonic() - self.last_imu < self.imu_timeout)

    def report_imu(self):
        alive = self.imu_alive()
        if alive == self.imu_alive_said:
            return
        if alive:
            self.get_logger().info('Gyroscope sending: turn rate from the gyroscope.')
        elif self.imu_alive_said is None:
            pass                                  # not started yet: nothing to report
        else:
            self.get_logger().warn(f'No gyroscope data for {self.imu_timeout} s: turn rate from the '
                                   'steering again until it comes back.')
        if alive or self.imu_alive_said is not None:
            self.imu_alive_said = alive

    def wake_odom(self):
        """Until /odom shows up, nudge vesc_to_odom with a steering-centre command."""
        if self.odom_seen or not self.auto_centre:
            return
        self.servo_pub.publish(Float64(data=float(self.servo_centre)))
        self.centre_sent += 1
        if self.centre_sent == 1:
            self.get_logger().info(
                f'No /odom yet: sending steering-centre ({self.servo_centre}) on '
                f'{self.servo_topic} to wake vesc_to_odom. Steering only, no motor.')
        elif self.centre_sent == 10:
            self.get_logger().warn(
                'Still no /odom after 10 s. Is vesc_odom.launch.py running?')

    def on_odom(self, msg: Odometry):
        if not self.odom_seen:
            self.odom_seen = True
            self.get_logger().info('/odom is arriving.')
        out = Odometry()
        out.header = msg.header
        out.child_frame_id = msg.child_frame_id
        out.pose = msg.pose
        out.twist = msg.twist
        stopped = motor_is_stopped(msg.twist.twist.linear.x, self.erpm_gain,
                                   self.erpm_offset, self.stopped_erpm)
        if stopped:
            out.twist.twist.linear.x = 0.0
            out.twist.twist.angular.z = 0.0
        if self.wheel_model_on and not stopped:
            out.twist.twist.linear.x, out.twist.twist.angular.z = correct_wheels(
                out.twist.twist.linear.x, out.twist.twist.angular.z,
                self.scale_left, self.scale_right, self.yaw_trim_per_m, self.speed_scale,
                self.curve)
        self.last_yaw_rate = out.twist.twist.angular.z
        self.last_vx = out.twist.twist.linear.x
        pc = [0.0] * 36
        for i in range(6):
            pc[i * 7] = BIG          # pose isn't fused; only velocities are
        tc = [0.0] * 36
        tc[0] = (self.stopped_std if stopped else self.vx_std) ** 2
        tc[7] = self.vy_std ** 2
        tc[14] = BIG
        tc[21] = BIG
        tc[28] = BIG
        # While the gyroscope sends, the wheels never pin the turn rate, not even when
        # stopped: the car can still be turned (carried, sliding with locked wheels) and
        # the gyroscope sees that. Without it, stopped wheels mean no turning, as before.
        if self.imu_alive():
            tc[35] = self.yawrate_std_with_imu ** 2
        else:
            tc[35] = (self.stopped_std if stopped else self.yawrate_std) ** 2
        out.pose.covariance = pc
        out.twist.covariance = tc
        self.odom_pub.publish(out)

    def on_fix(self, msg: NavSatFix):
        if msg.status.status < 0:
            return                                   # no fix: don't pass it on
        cov, kind = fix_with_accuracy(msg.position_covariance, self.gps_xy_std)
        msg.position_covariance = cov
        if kind is not None:
            msg.position_covariance_type = kind
        self.fix_pub.publish(msg)
        self.fixes_sent += 1
        if self.fixes_sent == 1:
            self.get_logger().info(
                f'First GPS fix passed on to {self.fix_out} '
                f'(accuracy set to {self.gps_xy_std} m).')

    def on_vel(self, msg: TwistStamped):
        ve, vn = msg.twist.linear.x, msg.twist.linear.y   # nmea driver: x = east, y = north
        speed = math.hypot(ve, vn)
        if not heading_is_trustworthy(speed, self.last_yaw_rate,
                                      self.min_speed, self.max_yaw_rate):
            return
        if not driving_forward(self.last_vx, self.min_speed):
            return        # reversing: the direction of travel is the opposite of the heading
        yaw = course_to_yaw(ve, vn)
        std = heading_std(speed, self.std_at_1ms, self.min_std)

        imu = Imu()
        imu.header.stamp = msg.header.stamp
        imu.header.frame_id = self.heading_frame
        qx, qy, qz, qw = yaw_to_quaternion(yaw)
        imu.orientation.x, imu.orientation.y = qx, qy
        imu.orientation.z, imu.orientation.w = qz, qw
        imu.orientation_covariance = [BIG, 0.0, 0.0,
                                      0.0, BIG, 0.0,
                                      0.0, 0.0, std ** 2]
        imu.angular_velocity_covariance[0] = -1.0     # not provided
        imu.linear_acceleration_covariance[0] = -1.0  # not provided
        self.heading_pub.publish(imu)

        self.headings_sent += 1
        if self.headings_sent == 1:
            self.get_logger().info(
                f'First GPS heading: {math.degrees(yaw):.1f} deg (0 = east, 90 = north) '
                f'at {speed:.2f} m/s. Global localisation is now oriented.')


def main():
    rclpy.init()
    node = FusionHelpers()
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
