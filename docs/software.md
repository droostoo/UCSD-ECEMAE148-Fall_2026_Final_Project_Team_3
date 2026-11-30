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