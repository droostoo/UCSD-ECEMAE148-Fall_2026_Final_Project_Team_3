## GPS Integration Testing

Testing was performed indoors with the physical robot stationary.

| Test | Expected Result | Result |
|---|---|---|
| GPS serial connection | Successful connection at 115200 baud | PASS |
| GPS topic publishing | Valid NavSatFix messages | PASS |
| Emergency status integration | Live latitude and longitude | PASS |
| GPS fix validation | Valid fix reported | PASS |
| GPS driver interruption | Coordinates cleared after timeout | PASS |
| GPS driver restart | Automatic recovery of GPS reporting | PASS |
| Status publishing continuity | Continuous reporting at 1 Hz | PASS |

The GPS driver was stopped and restarted multiple times to verify reliable timeout detection and recovery. The Emergency Manager remained operational throughout testing.

## Emergency Destination Testing

A test destination approximately 10 meters from the vehicle was published using the ROS 2 command-line interface.

| Test | Result |
|---|---|
| Destination reception | PASS |
| Target coordinate storage | PASS |
| Mission state transition | PASS |
| Haversine distance calculation | PASS |
| Continuous distance reporting | PASS |
| GPS interruption handling | PASS |
| Destination retention during GPS loss | PASS |
| Automatic distance recovery | PASS |
| Invalid coordinate detection | PASS |

The initial test produced distance measurements ranging from 9.47 to 10.46 meters.

During GPS interruption testing, the Emergency Manager continued publishing status messages while reporting unavailable current coordinates and remaining distance. Distance reporting automatically resumed following GPS recovery.


## SLAM and Nav2 Courtyard Testing

### Objective

Verify that the vehicle can simultaneously perform SLAM mapping, localization, and navigation costmap generation while manually driving through an outdoor environment.

### Testing Procedure

1. Launched the Godspeed sensor fusion and localization system.
2. Enabled LiDAR, IMU, wheel odometry, SLAM, and manual remote control.
3. Launched the Nav2 planner and global costmap.
4. Manually drove multiple laps around the courtyard.
5. Monitored SLAM and Nav2 costmap generation using Foxglove.
6. Compared the final SLAM map and global costmap dimensions.
7. Serialized and saved the SLAM pose graph.

### SLAM Map

![Courtyard SLAM Map](images/courtyard_slam.png)

The SLAM map represents the environment accumulated throughout the manual driving session.

### Nav2 Global Costmap

![Courtyard Nav2 Costmap](images/courtyard_costmap.png)

The Nav2 global costmap incorporates the SLAM occupancy grid, live LiDAR obstacles, and inflated traversal costs around obstacles.

### Results

| Metric | Initial Map | Final Map |
|---|---:|---:|
| Width | 223 cells | 1021 cells |
| Height | 301 cells | 948 cells |
| Resolution | 5 cm | 5 cm |
| Total cells | 67,123 | 967,908 |
| Physical width | 11.15 m | 51.05 m |
| Physical height | 15.05 m | 47.40 m |
| Map bounding area | 167.81 m² | 2419.77 m² |

The map bounding area increased by approximately 14.4 times during testing, including both explored and unexplored regions.

### Test Verification

| Test | Result |
|---|---|
| Simultaneous SLAM and Nav2 operation | Passed |
| Automatic costmap resizing | Passed |
| SLAM and costmap coordinate alignment | Passed |
| Live obstacle detection | Passed |
| Obstacle inflation | Passed |
| Robot footprint visualization | Passed |
| SLAM pose graph serialization | Passed |
| Saved map restoration | Pending |
| Hybrid A* path generation | Pending |
| Autonomous path following | Pending |

### Future Improvements

Further testing will focus on restoring saved maps, reducing false obstacle detections, generating collision-free Hybrid A* paths, and integrating autonomous vehicle control.
