#!/bin/bash
# Applies team 3's odometry calibration (2026-11-19) to the class stack.
# Run INSIDE the container:  bash /home/projects/final_project/apply_calibration.sh
F=/home/projects/ros2_ws/src/ucsd_robocar_hub2/ucsd_robocar_actuator2_pkg/config/vesc_odom.yaml
[ -f "$F" ] || { echo "Not found: $F (run this inside the container)"; exit 1; }
[ -f "$F.class_original" ] || cp "$F" "$F.class_original"
sed -i -E \
  -e 's|^( *speed_to_erpm_gain:).*|\1 4179.23|' \
  -e 's|^( *speed_to_erpm_offset:).*|\1 256.33|' \
  -e 's|^( *steering_angle_to_servo_gain:).*|\1 -1.0564|' \
  -e 's|^( *steering_angle_to_servo_offset:).*|\1 0.5038|' \
  -e 's|^( *wheelbase:).*|\1 0.317|' \
  -e 's|^( *port:).*|\1 /dev/vesc|' "$F"
echo "Applied. Current values:"
grep -n -E "speed_to_erpm|steering_angle_to_servo|wheelbase|port:" "$F"
[ -e /dev/vesc ] || echo "WARNING: /dev/vesc is not visible in this container (it needs -v /dev:/dev)."
echo "Now run: build_ros2"
