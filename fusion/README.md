# Localisation and mapping (sensor fusion) - Team 3

Maintainer: Yozawin Sanguansin ([yozawin](https://github.com/yozawin))

GPS + VESC wheel odometry fused with `robot_localization`, plus 2D LiDAR mapping
with `slam_toolbox`. An LSM6DSO gyroscope gives the turn rate (on by default since v36).
The car has no compass: absolute heading comes from the GPS course while the car drives
straight.

## Status (Dec 1, 2026)
| Part | Status |
|---|---|
| Wheel odometry -> local EKF (`/odometry/local`, 30 Hz) | Tested indoors, wheels off the ground |
| Zero drift at standstill, automatic `/odom` wake-up | Tested indoors |
| LiDAR in ROS (`/scan`, 10 Hz), orientation and self-hit arcs | Measured on the car |
| GPS position + GPS-course heading -> global EKF | Written, **not yet tested** (needs open sky) |
| One-command launch (`godspeed.launch.py`) and Foxglove view | Running on the car |
| Camera depth and point cloud (`camera:=true`) | Driver runs on the car; height and tilt calibrated from the floor |
| LiDAR mapping (`localizer2.launch.py`) | Written, **not yet run on the car** |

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

## Run everything (one terminal)
```
ros2 launch /home/projects/final_project/fusion/godspeed.launch.py teleop:=true localizer2:=true floor_filter:=true
```
(`godspeed.launch.py` was `bringup.launch.py` up to v35.) After launching, **don't touch or
drive the car until the terminal says READY**: `startup_guard.py` counts down while
everything starts and the gyro is zeroed, and the TX15 does nothing until then. The same
countdown shows in Foxglove if `/startup/marker` is ticked in the 3D panel. Ctrl-C stops
everything.

| Switch | Default | What it does |
|---|---|---|
| `motors` | `true` | Motor controller and wheel odometry. With `false`, `odom -> base_link` is held fixed (car standing still) |
| `lidar` | `true` | LiDAR driver and `/scan_filtered` |
| `imu` | `true` | Gyroscope gives the turn rate (filter 1 and 2). If it stops sending, the steering takes over by itself |
| `camera` | `true` | OAK-D Lite colour and depth (`/oak/...`) plus a light 3D point cloud (`/oak/points_view`). Stop the class camera launch first |
| `countdown` | `true` | The startup countdown and the TX15 hold that goes with it |
| `foxglove` | `true` | Foxglove bridge (`ws://<car>:8765`) |
| `foxglove_readonly` | `true` | Viewers can watch but not drive the car or change settings |
| `wheel_model` | `true` | Wheel corrections: distance x1.046; turn factors only matter if the gyro stops. `false` = raw wheels |
| `localizer2` | `false` | Localizer 2 (filter 2): LiDAR map + SLAM + wheels + gyro, + GPS by itself when usable. Old name `mapping:=true` still works |
| `map_filter` | `true` | With `localizer2`: run filter 2. `false` = slam_toolbox alone places the car on the map |
| `gps` | `auto` | `auto`: with `localizer2`, the GPS driver starts if the receiver is plugged in. `true`: always (needed for `global_ekf`). `false`: never |
| `global_ekf` | `false` | The older east/north GPS filter, without a map. Needs `gps:=true`; not together with `localizer2` |
| `teleop` | `false` | Drive with the TX15 through ROS (`rc_teleop.py` -> `/teleop`). Don't run Donkey Car at the same time |
| `floor_filter` | `false` | Remove LiDAR readings that could be the tilted beam hitting the floor ahead of the car |
| `camera_grid` | `false` | Camera obstacle layer (paused, rough). Needs the camera and `localizer2` |

## Drive with the TX15 through ROS
TX15 -> RP4TD-M -> Arduino (ELRSController firmware) -> `/dev/input/js0` -> `rc_teleop.py`
-> `/teleop` (priority 100, above autonomy on `/drive`) -> `ackermann_mux` -> VESC.

| Control | Joystick | Notes |
|---|---|---|
| Steering | axis 0 | capped at `max_steer` (0.415 rad = 23.8 deg, just inside the VESC servo limits) |
| Throttle | axis 3 | full stick = 4.11 m/s both ways (75% of the VESC's 23,250 ERPM limit). Half stick is already ~2 m/s |
| Kill (SA) | button 11 | on = killed. The Arduino also turns it on when the radio link is lost |

- Killed, or joystick missing: the node keeps sending STOP on `/teleop`, so autonomy
  can't move the car either.
- After a kill or at start, the throttle must sit centred for 0.5 s before the sticks work.
- Sticks are read the moment the Arduino sends a change and published straight away
  (at most 100 per second; 20 per second when nothing changes).
- Pulling the stick back reverses the motor straight away (no brake step). Come back
  through centre before reversing at speed.
- STOP is `stop_speed` = -0.0613 m/s, which the class conversion turns into 0 ERPM
  (0 m/s would ask for 256 ERPM).
- Check the directions without sending anything: `python3 rc_teleop.py --check`.
  If forward or left comes out backwards, flip `throttle_sign` or `steer_sign` in
  `config/fusion.yaml`.

## Run the fusion on its own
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
ros2 launch /home/projects/final_project/fusion/godspeed.launch.py localizer2:=true
python3 /home/projects/final_project/fusion/save_map.py     # writes map.png
```

## Sensor positions (measured Dec 1, 2026; from `base_link`)
| Sensor | Forward | Left | Up | Notes |
|---|---|---|---|---|
| LiDAR (frame `laser`) | 0.395 m | 0 | 0.145 m | 0 deg = straight ahead, +90 = left |
| OAK-D Lite (colour lens) | 0.320 m | 0 | 0.263 m | 10.1 deg down, right side 2.4 deg higher (from `floor_calib.py`) |
| GPS antenna (frame `gps`) | 0.186 m | 0.050 m | 0.135 m | |
| IMU, LSM6DSO (frame `imu_link`) | 0.080 m | 0.044 m | 0.136 m | Measured Dec 2. Chip side up, x axis pointing backward |

The LiDAR sees the camera post (171-189 deg) and the GPS antenna (160-166 deg).
`scan_filter.py` blocks 158-191 deg. If anything on the car moves, re-run
`self_hits.py` and update `scan_filter.blocked_arcs_deg` in `config/fusion.yaml`.

## LiDAR tilt and the floor filter
The LiDAR sits about 1.5 deg nose-down (phone on the LiDAR, 2026-12-01: 1 to 2 deg, no
roll). Its beam starts 14.5 cm up and drops as it goes forward, so it hits the floor
somewhere between 3 and 17 m ahead depending on the exact tilt. slam_toolbox takes
those hits for a wall that moves with the car.

`godspeed.launch.py floor_filter:=true` removes every reading that could be the floor
for any tilt in `lidar_pitch_deg` +/- `pitch_tolerance_deg` (`config/fusion.yaml`).
With 1.5 +/- 1.0 deg that is everything more than 2.87 m ahead of the LiDAR. The sides
and rear keep the full 12 m. A tighter tolerance or a levelled LiDAR gives more range
ahead. The LiDAR's position in the TF tree is unchanged (still level).

## Replaying a recorded drive
`replay.launch.py` plays a recording's raw sensor data (`/scan`, `/odom`, `/tf_static`)
through one setup, with no car. Stop `godspeed.launch.py` first.
```
ros2 launch /home/projects/final_project/fusion/replay.launch.py setup:=slam name:=slam_basic
python3 /home/projects/final_project/fusion/compare_runs.py
```
`setup`: `wheels` (wheel odometry only), `slam` (slam_toolbox as on the car), `slam_ekf`
(slam_toolbox's position and the wheel speeds fused by a Kalman filter, `config/map_filter.yaml`, the same filter the car runs with `localizer2:=true`).
Other arguments: `slam_profile` (`default`/`tuned`), `floor_filter`, `yaw_rate_scale`,
`name`, `bag`. Results go to `/home/projects/replays/<name>/`. Not yet run on the car.

To run every setup at once, each in its own ROS domain, and print the comparison:
```
python3 /home/projects/final_project/fusion/replay_all.py
```

Wheel model: `fit_wheels.py` (no ROS) compares the wheels with SLAM in the replay results
and fits a turn scale, a steering-centre pull and a distance scale. It saves them to
`/home/projects/replays/wheel_fit.yaml`; `replay_all.py --wheel-fit --repeat 2` then replays
the drive with corrected wheels on their own and under each kind of SLAM. The car's own
config is not changed by any of this.

## Two filters
| | Built from | Property | Topic / TF |
|---|---|---|---|
| Local (`ekf_local`) | wheels + gyro | Smooth, never jumps, drifts slowly | `/odometry/local`, `odom -> base_link` |
| Map (`ekf_map`, with `localizer2:=true`) | SLAM + wheels + gyro, + GPS when usable | No drift, can step when corrected | `/odometry/map`, `map -> odom` |

The map filter runs whenever `localizer2:=true` (since v34; `map_filter:=false` gives slam_toolbox
alone, as before). GPS needs no switch: the driver starts if the receiver is plugged in, and
`gps_to_map.py` passes fixes on only while they agree with the car's own motion and after
GPS has been lined up with the map, which takes a stretch of driving (about 25 m in
simulation). `/gps/map_status` and the log say `NO FIX`, `POOR`, `LINING UP` or `IN USE`.
Since v37 a fix is judged two ways, both against the car's own motion only: its step
since the last fix, and whether the last ~20 fixes follow the path wheels + gyro drove
(`shape_max_miss`, `shape_max_turn_deg`). The uncertainty the filter is given is the miss
measured, never less than `gps_xy_std`. No fixes are passed on while the car stands. Going
through a building, GPS drops out (`POOR` / `NO FIX`) and rejoins by itself with the same
line-up, 5 to 20 s after the signal is clean.
In the open, where the LiDAR sees too little to match, the SLAM position hardly counts
and GPS + wheels + gyro carry the position. When the LiDAR sees enough again, SLAM's
uncertainty comes back down over `settle_s` (3 s) so the position eases over. The map's axes are those of SLAM (where and
which way the car started), not east/north. The east/north filter (`global_ekf:=true`,
without mapping) still exists and is unchanged.

## Camera obstacle grid
`godspeed.launch.py camera:=true camera_grid:=true` (with `localizer2:=true`) turns the camera's
depth into a map layer: `/camera/obstacle_grid` (10 cm cells: obstacle / seen and clear /
not known) and `/camera/obstacle_points`. A cell becomes an obstacle only after three depth
frames agree, and is cleared when the camera later sees past it or sees ground there, so
single-frame noise and flicker never reach the map. Height is measured from where the
wheels are (the calibrated camera mount), not from a floor found in the image: indoors a
plain floor returns no depth. Depth is used out to 4 m. Low objects are only caught close
up (about 8 cm at 1 m, 14 cm at 3 m). Off by default; settings under `obstacle_grid` in
`config/fusion.yaml`.

## IMU (gyroscope)
SparkFun LSM6DSO on the Pi's I2C pins (3.3 V pin 1, SDA pin 3, SCL pin 5, and a ground),
address 0x6b on `/dev/i2c-1`. It is a 3.3 V board: never connect it to a 5 V pin.

`godspeed.launch.py` (with `imu`, on by default) starts `imu_reader.py` (`/imu/data`, about 104 messages a
second) and both filters take the turn rate from the gyroscope instead of from the
steering command. The wheels still give speed and distance. With `imu:=false` nothing
changes.

- Keep the car still for 2 s after starting. The reader measures the gyro's zero whenever
  the wheels are stopped and the sensors are quiet, and says `Gyro zeroed` in the log.
- `python3 imu_reader.py --check` (launch stopped) shows readings per second, the zero
  and the turn rate without ROS.
- Record `/imu/data` and `/imu/temperature` with every drive. `replay.launch.py imu:=true`
  can then replay the drive with the gyroscope. `replay_all.py --bag <recording>` runs the
  gyroscope set on an indoor recording (wheels only, wheels + gyroscope, SLAM on each, SLAM
  held tighter and looser to the gyroscope, SLAM + Kalman filter); `--gps` does the outdoor one.
- Only one program can read the IMU at a time: stop the launch before `--check`.
- The gyroscope measures how much the car turns, not which way it points. Absolute
  heading still comes from the GPS course (outdoors) or from SLAM (indoors).

## GPS fusion (outdoors)
`godspeed.launch.py teleop:=true gps:=true global_ekf:=true` runs the GPS driver, turns the
GPS direction of travel into a heading (forwards, above 1 m/s, roughly straight) and fuses
wheels + GPS position + heading in `ekf_global`. The car has no compass: until the first
`First GPS heading` log line, the position on the map is not reliable.

First outdoor test (2 Dec): the fused position ended 37 m from the GPS. Cause: the filter
trusted the driver's 0.1 m accuracy claim and had a threshold that rejected "impossible"
GPS positions, so once it had drifted it rejected all of them. Fixed in v24: GPS accuracy
is set to `gps_xy_std` (1.0 m) and both rejection thresholds are gone.

Wheel model (on by default since v25): the wheel odometry under-counts turns and distance.
`fusion_helpers` multiplies them by the measured factors in `config/fusion.yaml` before
anything else uses them. `wheel_model:=false` switches it off.

Check a recording with `python3 gps_report.py <recording>`. Replay an outdoor recording
through the current settings with `python3 replay_all.py --gps`.

## Files
- `godspeed.launch.py` - starts everything from one terminal (was `bringup.launch.py`)
- `fusion.launch.py` - sensor transforms, GPS driver, helper, both EKFs, navsat_transform
- `config/fusion.yaml` - EKF / navsat / helper settings
- `fusion_helpers.py` - adds covariance to `/odom`, zeroes speed at standstill,
  wakes `/odom`, turns GPS course into `/gps/heading`
- `localizer2.launch.py`, `config/slam.yaml` - localizer 2: slam_toolbox mapping and filter 2 (started by `godspeed.launch.py localizer2:=true`; was `mapping.launch.py`)
- `config/oak.yaml` - OAK-D Lite driver settings (768x432 colour and depth at 10 fps, strict depth with speckle and spatial filters)
- `depth_cloud.py` - depth image -> `/oak/points_view` (every 4th pixel, 5 clouds/s)
- `obstacle_grid.py` - depth image -> `/camera/obstacle_grid`: obstacles the camera sees, voted over several frames
- `floor_calib.py` - measures the camera's real height, pitch and roll by fitting a plane to
  the floor in the depth image (`--live` shows how they change as the suspension moves)
- `scan_filter.py` - `/scan` -> `/scan_filtered`
- `self_hits.py` - lists LiDAR directions that hit the car itself
- `save_map.py` - saves `/map` as a PNG
- `replay.launch.py` - replay a recording through wheels / SLAM / SLAM + the map filter
- `config/map_filter.yaml` - the map filter (`ekf_map`), the SLAM relay and `gps_to_map`
- `gps_to_map.py` - lets GPS into the map filter by itself when its fix is good and it has been lined up with the map
- `slam_pose_relay.py` - slam_toolbox's `/pose` with a fixed uncertainty, for the SLAM + Kalman filter setup
- `localizer_report.py` - from a recording: is localizer 2 behaving, how each path fits GPS, jumps, and settings worth trying (changes nothing)
- `gps_check.py` - the GPS hand-over logic on six made-up drives (no arguments) or on recordings, old logic against new (changes nothing)
- `trajectory_logger.py` - writes each replay's positions and map to `/home/projects/replays/<name>/`
- `compare_runs.py` - table of end error, jumps and map size for every replay (no ROS needed)
- `replay_all.py` - runs all replays at the same time and then `compare_runs.py`
- `compare_paths.py` - shows when during the drive two replays start to disagree, and draws all paths (no ROS needed)
- `scan_check.py` - how much the car really turned between two moments, from the LiDAR scans alone (referee for the replays)
- `gps_probe.py` - read-only check of the GPS: who is using the port, whether there is a fix, which launch command fits
- `fit_wheels_gps.py` - calibrates the wheel model against GPS from a whole outdoor drive, with a held-out-half check for each model
- `gps_report.py` - from an outdoor recording: GPS quality, the wheels' distance and turn errors measured against GPS, and how well the fused position follows GPS
- `fit_wheels.py` - fits the wheel odometry's turn, pull and distance errors against SLAM (no ROS needed)
- `live_from_bag.py` - reads what the car itself worked out during the drive from the recording
- `rc_teleop.py` - TX15 joystick -> `/teleop`, with kill switch and re-arm (`--check` to test without ROS); holds the car stopped during the startup countdown
- `startup_guard.py` - the countdown after launching: HANDS OFF until everything is up and the gyro is zeroed
- `imu_reader.py` - LSM6DSO gyroscope + accelerometer -> `/imu/data`, zeroes the gyro whenever the car is still (`--check` to test without ROS)
- `terrain_map.py` - with `terrain:=true`: paints the terrain classes onto the map (`/terrain/map_points` coloured, `/terrain/grid` as cost)
- `map_build.py <recording> <name>` - car not running: builds the LiDAR map and the terrain and depth layers from a recording (settings such as `--loop-search` can be changed per build) and saves them like `map_save.py`
- `map_save.py <name>` - saves the LiDAR map, terrain layer, combined cost and a picture to `/home/projects/maps/<name>/`
- `map_play.py <name>` - car not running: publishes a saved map and a pretend car, to try a route planner on it
- `oak_terrain.py` + `oak_camera.py` - with `camera:=true terrain:=true`: the camera run from the terrain environment (PP-LiteSeg from `terrain_ai`), publishing depth on the usual topics plus `/terrain/labels` and `/terrain/overlay/compressed` (`oak_camera.py --check` looks at the camera without ROS)
- `imu_attitude.py` - the car's pitch and roll and its own acceleration from the IMU -> `/car/pitch_deg`, `/car/roll_deg`, `/car/accel`, `/imu/car` (publishes only; `attitude:=false` leaves it out)
- `imu_plate.py` - from a recording of the car standing, turned half a turn, standing: how the IMU's plate sits on the car; `--save` writes `config/imu_plate.yaml` for `imu_attitude.py` (`--selftest` runs anywhere)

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
