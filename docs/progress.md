# Development Progress
- This page will showcase the progress we have made so far. 

## Nov 15, 2026
- Established the Emergency Response Vehicle Project Concept
- Created Final Project GitHub Repo
- Configured MKDocs and GitHub Pages for project documentation
- Identified GPS navigation, machine learning, ROS 2, and LLM integration as core deliverables

## Nov 19, 2026
- Cloned Final Project repo onto the Raspberry Pi
- Configured local Git commit identity 
- Created a dedicated Docker container named emergency_vehicle_team3
- Reused the existing UCSD RoboCar Docker image 
- Mounted the Final project repo into the Docker container to preserve source code changes
- Verified ROS 2 jazzy installation
- Built new ROS 2 workspace in our Docker environment
- Created emergency_manager Python package

## Nov 19, 2026 - Odometry Calibration
*Contributor: Yozawin Sanguansin*

- Switched from the class calibration values to my own, measured on our car
    - Wrote calib_drive.py to run fixed-speed straights and fixed-steering circles while logging VESC and GPS data, and calib_fit.py to fit the values
    - Speed fitted against GPS Doppler speed: speed_to_erpm_gain 4179.23, offset 256.33 (class: 4921.82, 93.59), error 0.013 m/s over 0.67 to 2.10 m/s
        - Class values under-read our speed by about 12%
    - Steering fitted from turning circles measured by GPS and tape measure: steering_angle_to_servo_gain -1.0564, offset 0.5038 (class: +1.2135, 0.4), error 0.6 degrees
        - Class values had the steering direction reversed for our car
    - Measured wheelbase 0.317 m (class: 0.34 m)
    - Valid range: about 8 degrees of steering each way (servo 0.35 to 0.65), forward speeds 0.67 to 2.10 m/s
    - apply_calibration.sh writes the calibrated values into vesc_odom.yaml
- Switched from the class /cmd_vel driver to my Ackermann motor setup (vesc_odom.launch.py)
    - Commands on /drive in real units: speed in m/s, steering angle in radians
    - Publishes wheel odometry on /odom

## Nov 22, 2026
- Visualized LIDAR data with RVIZ
- Implemented YOLO AI camera detection model trained on COCO dataset

## Nov 24, 2026
- Implemented prediction script into GPS navigation successfully
- Tuned PID control to finish GPS lap
- Visualized GPS path from Donkeycar local webpage

## Nov 29, 2026
- Established remote development using VS Code
- Verified access to Pi and Docker dev environment
- Created emergency_manager_node that publishes to emergency/status the status of the robot using JSON
    - Had an issue with building, had to remove the existing package specific build and install and then rebuild with colcon build
- Point One GPS receiver integrated into Emergency Manager using nmea_navsat_driver package
    - Subscribed to /fix topic to get fix status 
    - Live lat and long data implemented into emergency manager node reporting
- Emergency destination reception implemented
    - Created /emergency/destination subscriber 
    - Utilized sensor_msgs/msg/NavSatFix for target coordinates
    - Distance calculation using Haversine Formula 
        - Calculates distance to target GPS coordinates in meters
    - Target coordinates remain stored during GPS interruptions
    - Robot recovers previous state upon GPS interruptions

## Dec 1, 2026

![](imgs/rover_cover.png)

### Updates on Emergency Response Robot:

- Finished GPS laps
- Created `emergency_manager_node.py` 
    - Publish the gps status
    - Subscribe to `NavSatFix/fix`
    - Subscribe to `/emergency/destination`
    - Receive a GPS coordinate and calculate the distance to the target coordinate from where the robot is at


### Sensor Fusion, LIDAR and Diagnostics
*Contributor: Yozawin Sanguansin*

- Sensor diagnostics
    - Wrote a read-only script (sensor_diag.py) that reports what the LIDAR and OAK-D Lite provide and which ROS packages are installed
    - LIDAR: LD06/LD19 family, 10 scans per second, about 500 points per scan
    - OAK-D Lite: 640x480 depth at 29 frames per second, no IMU
    - Motor controller (Autoro AESC V6.7) reports all-zero IMU data
- Hardware changes
    - Tilted the camera from about 20 degrees down to about 9 degrees down so it sees people and landmarks as well as the ground
    - Measured the LIDAR, camera and GPS antenna positions from the rear axle
    - Tidied wiring out of the LIDAR scan plane
- Sensor fusion (fusion folder)
    - Fused VESC wheel odometry and GPS using robot_localization: a local filter (wheels) and a global filter (wheels + GPS)
    - Verified the local filter indoors with the wheels off the ground
    - Found and fixed a standstill drift of -0.06 m/s caused by the ERPM offset in the speed calibration
    - Found that vesc_to_odom publishes nothing until it receives a steering command, added an automatic wake-up
    - GPS position and heading not yet tested outdoors
- LIDAR
    - Verified scan orientation (0 degrees = ahead, +90 = left)
    - Measured which directions hit the car itself and added a filter that removes 158 to 191 degrees
    - Wrote a slam_toolbox mapping launch (not yet run)
- Tooling
    - Connected the car to home Wi-Fi for remote work
    - Installed foxglove_bridge in the container for 3D visualization


### Obstacles and Hindrances

- The Rain


### Next Steps:

- Test Test Test

![](imgs/12-1_Gantt_chart.png)

## Dec 3, 2026

- Installed Nav2 planning and costmap packages into our Docker environment
- Resolved a dependency compatibility issue with the Nav2 lifecycle manager
- Implemented the Smac Hybrid A* path planner
    - Forward-only Dubins motion model
    - Minimum turning radius of 2.3 meters
    - Disabled path planning through unknown space
- Implemented live LiDAR-based obstacle detection and costmap inflation
- Configured the physical robot footprint for collision checking
    - Measured length of 49.53 cm and width of 26.67 cm
    - Added 2 cm of collision padding
- Integrated Nav2 with the Godspeed localization and sensor fusion architecture
- Successfully integrated SLAM occupancy data into the Nav2 global costmap
- Conducted multiple manual driving laps around the courtyard while simultaneously generating SLAM and navigation costmaps
- Verified automatic global costmap resizing as the mapped environment expanded
- Successfully serialized the courtyard SLAM pose graph
    - Saved both the pose graph and associated scan data
    - Uploaded the saved map to GitHub for future navigation testing
