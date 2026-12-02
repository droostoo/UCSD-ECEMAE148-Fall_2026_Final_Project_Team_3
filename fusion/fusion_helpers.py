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

4. Wake-up for /odom
   vesc_to_odom publishes nothing until it has seen one steering command.
   Until /odom arrives, this sends the steering-centre position once a second.
   It moves only the steering servo, never the motor.

Run (normally from fusion.launch.py):
    python3 fusion_helpers.py --ros-args -r __node:=fusion_helpers
"""
import math

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TwistStamped
from sensor_msgs.msg import Imu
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
        self.stopped_std = p('odom_stopped_std', 0.01).value  # m/s and rad/s when stopped
        # standstill correction (same numbers as vesc_odom.yaml)
        self.erpm_gain = p('speed_to_erpm_gain', 4179.23).value
        self.erpm_offset = p('speed_to_erpm_offset', 256.33).value
        self.stopped_erpm = p('stopped_erpm', 150.0).value
        # wake-up for /odom
        self.auto_centre = p('auto_centre_steering', True).value
        self.servo_centre = p('steering_centre_servo', 0.5038).value
        self.servo_topic = p('servo_topic', '/commands/servo/position').value
        # GPS-heading gating and uncertainty
        self.min_speed = p('heading_min_speed', 1.0).value          # m/s
        self.max_yaw_rate = p('heading_max_yaw_rate', 0.15).value   # rad/s
        self.std_at_1ms = math.radians(p('heading_std_deg_at_1ms', 5.0).value)
        self.min_std = math.radians(p('heading_min_std_deg', 2.0).value)

        self.last_yaw_rate = 0.0
        self.headings_sent = 0
        self.odom_seen = False
        self.centre_sent = 0

        self.odom_pub = self.create_publisher(Odometry, self.odom_out, 10)
        self.heading_pub = self.create_publisher(Imu, self.heading_out, 10)
        self.create_subscription(Odometry, self.odom_in, self.on_odom, 20)
        self.create_subscription(TwistStamped, self.vel_in, self.on_vel, 10)
        self.servo_pub = self.create_publisher(Float64, self.servo_topic, 1)
        self.create_timer(1.0, self.wake_odom)
        self.get_logger().info(
            f'odom {self.odom_in} -> {self.odom_out}; '
            f'GPS course {self.vel_in} -> {self.heading_out} '
            f'(when speed >= {self.min_speed} m/s and |yaw rate| <= {self.max_yaw_rate} rad/s)')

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
        self.last_yaw_rate = out.twist.twist.angular.z
        pc = [0.0] * 36
        for i in range(6):
            pc[i * 7] = BIG          # pose isn't fused; only velocities are
        tc = [0.0] * 36
        tc[0] = (self.stopped_std if stopped else self.vx_std) ** 2
        tc[7] = self.vy_std ** 2
        tc[14] = BIG
        tc[21] = BIG
        tc[28] = BIG
        tc[35] = (self.stopped_std if stopped else self.yawrate_std) ** 2
        out.pose.covariance = pc
        out.twist.covariance = tc
        self.odom_pub.publish(out)

    def on_vel(self, msg: TwistStamped):
        ve, vn = msg.twist.linear.x, msg.twist.linear.y   # nmea driver: x = east, y = north
        speed = math.hypot(ve, vn)
        if not heading_is_trustworthy(speed, self.last_yaw_rate,
                                      self.min_speed, self.max_yaw_rate):
            return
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
