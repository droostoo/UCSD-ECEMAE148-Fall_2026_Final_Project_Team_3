import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import json
from sensor_msgs.msg import NavSatFix, NavSatStatus
from rclpy.qos import qos_profile_sensor_data
import math
import time


class EmergencyManager(Node):

    def __init__(self):
        super().__init__('emergency_manager')
        

        # Mission information
        self.mission_state = 'IDLE'
        self.status_message = 'Waiting for emergency request'

        # GPS information
        self.current_latitude = None
        self.current_longitude = None
        self.target_latitude = None
        self.target_longitude = None
        self.distance_remaining = None
        self.gps_fix = False
        self.last_gps_update = None
        self.gps_timeout = 3.0

        # Vehicle information
        self.speed = None
        self.battery_voltage = None

        # Emergency information
        self.emergency_detected = None

        # Create status publisher
        self.status_publisher = self.create_publisher(
            String,
            '/emergency/status',
            10
        )

        # Subscribe to GPS position
        self.gps_subscriber = self.create_subscription(
            NavSatFix,
            '/fix',
            self.gps_callback,
        qos_profile_sensor_data
        )

        # Publish status every second
        self.timer = self.create_timer(
            1.0,
            self.publish_status
        )

        self.get_logger().info(
            'Emergency Manager initialized'
        )

    def gps_callback(self, msg):

        self.last_gps_update = time.monotonic()

        # Verify GPS fix and coordinate validity
        self.gps_fix = (
            msg.status.status >= NavSatStatus.STATUS_FIX
            and math.isfinite(msg.latitude)
            and math.isfinite(msg.longitude)
            and -90.0 <= msg.latitude <= 90.0
            and -180.0 <= msg.longitude <= 180.0
        )

        if self.gps_fix:
            self.current_latitude = msg.latitude
            self.current_longitude = msg.longitude

        else:
            self.current_latitude = None
            self.current_longitude = None
    
    def publish_status(self):

        # Detect stale GPS information
        if (
            self.last_gps_update is None
            or time.monotonic() - self.last_gps_update > self.gps_timeout
        ):
            self.gps_fix = False
            self.current_latitude = None
            self.current_longitude = None

        status = {
            'timestamp': self.get_clock().now().nanoseconds / 1e9,
            'mission_state': self.mission_state,
            'message': self.status_message,
            'current_latitude': self.current_latitude,
            'current_longitude': self.current_longitude,
            'target_latitude': self.target_latitude,
            'target_longitude': self.target_longitude,
            'distance_remaining_m': self.distance_remaining,
            'gps_fix': self.gps_fix,
            'speed_mps': self.speed,
            'battery_voltage': self.battery_voltage,
            'emergency_detected': self.emergency_detected
        }

        msg = String()
        msg.data = json.dumps(status)

        self.status_publisher.publish(msg)


def main(args=None):

    rclpy.init(args=args)
    node = EmergencyManager()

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
