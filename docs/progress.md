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
