# Localisation and mapping (sensor fusion) - Team 3

Maintainer: Yozawin Sanguansin ([yozawin](https://github.com/yozawin))

GPS + VESC wheel odometry fused with `robot_localization`, plus 2D LiDAR mapping
with `slam_toolbox`. The car has no compass or IMU: heading comes from the GPS
course while the car drives straight.

## Status (Dec 1, 2026)
| Part | Status |
|---|---|
| Wheel odometry -> local EKF (`/odometry/local`, 30 Hz) | Tested indoors, wheels off the ground |
| Zero drift at standstill, automatic `/odom` wake-up | Tested indoors |
| LiDAR in ROS (`/scan`, 10 Hz), orientation and self-hit arcs | Measured on the car |
| GPS position + GPS-course heading -> global EKF | Written, **not yet tested** (needs open sky) |
| LiDAR mapping (`mapping.launch.py`) | Written, **not yet run on the car** |

## Outputs for the rest of the team
| Topic / frame | What it is | Use it for |
|---|---|---|
| `/odometry/global` | Car pose in the `map` frame (x = east, y = north, metres) | GPS navigation, pathfinding |
| `/odometry/local` | Smooth pose in the `odom` frame (drifts slowly, never jumps) | Control loops |
| `/gps/filtered` | Fused position as latitude/longitude (`NavSatFix`, same type as `/fix`) | Status reporting, logging |
| `/scan_filtered` | LiDAR scan with the car's own body removed | Mapping, obstacle checks |
| TF `map -> odom -> base_link` | Standard REP-105 tree | SLAM, planners, viewers |

`base_link` = centre of the rear axle, at ground level. `map` origin = where the
GPS first locked. Heading: 0 = east, +90 deg = north.

## Run
```
# window 1 - motor controller + wheel odometry
ros2 launch ucsd_robocar_actuator2_pkg vesc_odom.launch.py topic_name:=ackermann_cmd
# window 2 - fusion
ros2 launch /home/projects/final_project/fusion/fusion.launch.py
```
Options for `fusion.launch.py`:
- `gps:=false` - don't start the GPS driver. **Use this when another launch already
  runs `nmea_navsat_driver`** (only one program can open the GPS port).
- `gps_port:=/dev/gps`, `gps_baud:=115200` - Point One receiver.
- `global_ekf:=false` - wheels only (indoors, or while `slam_toolbox` is mapping).

## Startup routine (outdoors)
1. Wait for a GPS fix (`ros2 topic echo /fix --field status --once` shows status >= 0).
2. Drive **straight at >= 1 m/s for ~5 m**. The log prints `First GPS heading: ...`.
3. From then on `/odometry/global` is oriented. Each straight stretch re-corrects heading.

## LiDAR mapping (not yet tested)
```
ros2 launch /home/projects/final_project/fusion/fusion.launch.py gps:=false global_ekf:=false
ros2 launch ucsd_robocar_sensor2_pkg lidar_ld06.launch.py
ros2 launch /home/projects/final_project/fusion/mapping.launch.py
python3 /home/projects/final_project/fusion/save_map.py     # writes map.png
```

## Sensor positions (measured Dec 1, 2026; from `base_link`)
| Sensor | Forward | Left | Up | Notes |
|---|---|---|---|---|
| LiDAR (frame `laser`) | 0.395 m | 0 | 0.145 m | 0 deg = straight ahead, +90 = left |
| OAK-D Lite (middle lens) | 0.320 m | 0 | 0.250 m | Pitched about 9 deg down |
| GPS antenna (frame `gps`) | 0.186 m | 0.050 m | 0.135 m | |

The LiDAR sees the camera post (171-189 deg) and the GPS antenna (160-166 deg).
`scan_filter.py` blocks 158-191 deg. If anything on the car moves, re-run
`self_hits.py` and update `BLOCKED_ARCS` in `mapping.launch.py`.

## Files
- `fusion.launch.py` - sensor transforms, GPS driver, helper, both EKFs, navsat_transform
- `config/fusion.yaml` - EKF / navsat / helper settings
- `fusion_helpers.py` - adds covariance to `/odom`, zeroes speed at standstill,
  wakes `/odom`, turns GPS course into `/gps/heading`
- `mapping.launch.py`, `config/slam.yaml` - slam_toolbox mapping
- `scan_filter.py` - `/scan` -> `/scan_filtered`
- `self_hits.py` - lists LiDAR directions that hit the car itself
- `save_map.py` - saves `/map` as a PNG

## Things to know
- `vesc_to_odom` must NOT publish TF (`publish_tf: false` in `vesc_odom.yaml`);
  `ekf_local` publishes `odom -> base_link`.
- `vesc_to_odom` publishes nothing until it sees a steering command;
  `fusion_helpers` sends the steering-centre position until `/odom` appears.
- With the motor stopped, raw `/odom` reports about -0.06 m/s (the ERPM offset in the
  speed calibration). Use `/odometry/local`, not `/odom`.
- `speed_to_erpm_gain` / `speed_to_erpm_offset` in `config/fusion.yaml` must match
  `vesc_odom.yaml`.
- The motor controller (Autoro AESC V6.7) reports all-zero IMU data.
