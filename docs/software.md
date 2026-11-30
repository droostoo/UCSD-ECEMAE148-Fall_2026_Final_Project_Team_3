## Emergency Manager

The Emergency Manager is a custom ROS 2 Python node responsible for coordinating mission information and reporting the vehicle's operational status.

### Implementation

| Property | Value |
|---|---|
| Package | `emergency_manager` |
| Executable | `emergency_manager_node` |
| Language | Python |
| ROS 2 Client Library | `rclpy` |
| Publishing Frequency | 1 Hz |
| Status Format | JSON |

### Status Information

The node provides a structured status report containing:

- Mission state and descriptive status message
- Current GPS coordinates
- Destination GPS coordinates
- Remaining distance to destination
- GPS fix status
- Vehicle speed
- Battery voltage
- Emergency detection status
- Message timestamp

Currently, sensor-dependent fields are initialized to null until the corresponding hardware and software subsystems are integrated.

### Running the Node

From the project's ROS 2 workspace:

```bash
source install/setup.bash
ros2 run emergency_manager emergency_manager_node
```

To monitor the published status:

```bash
ros2 topic echo /emergency/status --full-length
```

## GPS Integration

The vehicle uses the ROS 2 `nmea_navsat_driver` package to interface with the Point One GPS receiver.

| Parameter | Configuration |
|---|---|
| GPS receiver | Point One |
| Baud rate | 115200 |
| Serial device | `/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0` |
| ROS 2 topic | `/fix` |
| Message type | `sensor_msgs/msg/NavSatFix` |
| GPS timeout | 3 seconds |
| Status reporting frequency | 1 Hz |

The Emergency Manager subscribes to the GPS topic and validates incoming coordinates before incorporating them into `/emergency/status`.

If GPS messages stop arriving for more than three seconds, the Emergency Manager invalidates the GPS fix and clears the current coordinates. Reporting automatically resumes when valid GPS messages are received again.

Altitude is excluded from emergency status reports because the vehicle currently operates using two-dimensional ground navigation.

## Emergency Destination Management

The Emergency Manager receives target GPS coordinates through the `/emergency/destination` ROS 2 topic using the `sensor_msgs/msg/NavSatFix` message type.

Incoming coordinates are validated before being stored. Upon receiving a valid destination, the mission state transitions from `IDLE` to `DESTINATION_RECEIVED`.

The Haversine formula is used to calculate the straight-line surface distance between the vehicle's current GPS position and the emergency destination.

Distance calculations are updated at 1 Hz and included in the `/emergency/status` JSON message.

If GPS reception is interrupted, the target coordinates remain stored while the remaining distance is invalidated. Distance calculations automatically resume when a valid GPS fix is recovered.

Receiving a destination does not currently activate vehicle motion.