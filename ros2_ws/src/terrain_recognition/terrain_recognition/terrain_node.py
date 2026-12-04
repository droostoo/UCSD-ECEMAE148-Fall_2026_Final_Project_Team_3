import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import time


class TerrainRecognition(Node):

    def __init__(self):
        super().__init__('terrain_recognition')

        self.bridge = CvBridge()
        self.frame_count = 0
        self.last_time = time.monotonic()

        self.subscription = self.create_subscription(
            Image,
            '/camera/color/image_0',
            self.image_callback,
            qos_profile_sensor_data
        )

        self.get_logger().info(
            'Terrain recognition node started.'
        )

        self.get_logger().info(
            'Waiting for camera images...'
        )

    def image_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(
            msg,
            desired_encoding='bgr8'
        )

        self.frame_count += 1
        current_time = time.monotonic()

        if current_time - self.last_time >= 2.0:

            fps = self.frame_count / (
                current_time - self.last_time
            )

            height, width = frame.shape[:2]

            self.get_logger().info(
                f'Receiving camera images | '
                f'{width}x{height} | '
                f'{fps:.2f} FPS'
            )

            self.frame_count = 0
            self.last_time = current_time


def main(args=None):
    rclpy.init(args=args)
    node = TerrainRecognition()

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
