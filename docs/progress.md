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
<img src="imgs\rover_cover.png">

### Updates on Emergency Response Robot:

- Finished GPS laps
- Created `emergency_manager_node.py` 
    - Publish the gps status
    - Subscribe to `NavSatFix/fix`
    - Subscribe to `/emergency/destination`
    - Receive a GPS coordinate and calculate the distance to the target coordinate from where the robot is at


### Obstacles and Hindrances

- The Rain


### Next Steps:

- Test Test Test


<img src="imgs\12-1_Gantt_chart.png">
