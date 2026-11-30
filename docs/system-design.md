# System Design 

## System Overview

## ROS 2 Communication Interfaces

### Implemented Topics

| Topic | Message Type | Publisher | Frequency |
|---|---|---|---|
| `/emergency/status` | `std_msgs/msg/String` | Emergency Manager | 1 Hz |

The status topic contains a JSON-formatted message representing the vehicle's current mission information and operational status.

Future subscribers will include the remote base station and vehicle monitoring dashboard.