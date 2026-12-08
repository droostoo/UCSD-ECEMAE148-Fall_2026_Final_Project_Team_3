#!/usr/bin/env bash
# car_check.sh - READ-ONLY check that the car is ready for today's work. Changes nothing.
#   On the Pi host:   bash ~/car_check.sh
# It looks at the Pi, then runs itself inside the car's container. Paste the whole output back.
# Lines start with OK, LOOK (needs a decision) or INFO.
if [ -f /.dockerenv ]; then WHERE="CONTAINER"; else WHERE="PI HOST"; fi
sec()  { echo; echo "=== [$WHERE] $1 ==="; }
ok()   { echo "OK    $*"; }
look() { echo "LOOK  $*"; }
info() { echo "INFO  $*"; }

if [ "$WHERE" = "PI HOST" ]; then
  echo "######## car_check on $(hostname), $(date '+%Y-%m-%d %H:%M') ########"
  sec "Network (the address for Foxglove)"
  info "addresses: $(hostname -I 2>/dev/null)   ->  ws://<first address>:8765"

  sec "Plugged in"
  for d in /dev/gps /dev/ttyUSB0 /dev/ttyUSB1 /dev/ttyACM0 /dev/ttyACM1; do
    [ -e "$d" ] && info "$d -> $(readlink -f "$d")"
  done
  [ -e /dev/gps ] && ok "GPS receiver is there (/dev/gps)" || look "no /dev/gps: GPS unplugged, or on another port"
  cam=$(lsusb 2>/dev/null | grep -i -E '03e7|movidius|luxonis')
  if [ -n "$cam" ]; then
    ok "camera on USB: $cam"
    bus=$(echo "$cam" | sed -E 's/^Bus 0*([0-9]+).*/\1/'); dev=$(echo "$cam" | sed -E 's/.*Device 0*([0-9]+).*/\1/')
    speed=""
    for p in /sys/bus/usb/devices/*; do
      [ -f "$p/busnum" ] && [ -f "$p/devnum" ] || continue
      [ "$(cat "$p/busnum")" = "$bus" ] && [ "$(cat "$p/devnum")" = "$dev" ] && speed=$(cat "$p/speed" 2>/dev/null)
    done
    case "$speed" in
      5000|10000) ok "camera link speed ${speed} Mbit/s (USB 3)";;
      480) look "camera link speed 480 Mbit/s: USB 2. Use the USB 3 cable in a BLUE port";;
      *) info "camera link speed: ${speed:-unknown}";;
    esac
  else
    look "camera not seen on USB (unplugged, or no power)"
  fi

  sec "Disk"
  df -h / | tail -1 | awk '{print "INFO  " $4 " free of " $2 " (" $5 " used)"}'
  free_gb=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
  [ "${free_gb:-0}" -ge 8 ] && ok "room for recordings" || look "under 8 GB free: a recording with the camera is about 1 GB a minute"

  sec "Team repo"
  r="$HOME/UCSD-ECEMAE148-Fall_2026_Final_Project_Team_3"
  if [ -d "$r/.git" ]; then
    G() { git -c safe.directory='*' -C "$r" "$@"; }
    info "branch: $(G branch --show-current)"
    info "last 8 commits here (hash, author, subject):"
    G log --format='        %h  %<(20,trunc)%an %s' -8
    info "commit 240421a (the one holding localizer_report.py):"
    G show --stat --format='        %h  %an <%ae>  %ad' --date=short 240421a 2>/dev/null | head -8 || info "        not in this copy"
    if G rev-parse -q --verify main >/dev/null; then
      d=$(G diff --stat main -- fusion | tail -1)
      [ -z "$d" ] && ok "fusion/ on this branch is the same as on main" || look "fusion/ differs from main: $d"
    fi
    info "fusion version on the car: $(head -1 "$r/fusion/VERSION.txt" 2>/dev/null || echo 'no VERSION.txt')"
    info "not committed in fusion/ and navigator/:"
    G status --short --untracked-files=all -- fusion navigator | sed 's/^/        /' | head -30
    info "git cme alias: $(G config --get alias.cme >/dev/null && echo present || echo MISSING)"
  else
    look "repo folder not found at $r"
  fi

  sec "Container"
  c=$(docker ps --format '{{.Names}}' 2>/dev/null | grep -m1 -i team3)
  if [ -n "$c" ]; then
    ok "container running: $c"
    docker exec -i "$c" bash -s < "$0"
  else
    look "container not running (or docker needs sudo). Start it, then run this again."
  fi
  echo; echo "######## end of car_check ########"
  exit 0
fi

# ------------------------------------------------------------------ inside the container
[ -f /opt/ros/jazzy/setup.bash ] && source /opt/ros/jazzy/setup.bash
for w in /home/projects/ros2_ws /home/projects/sensor2_ws; do [ -f "$w/install/setup.bash" ] && source "$w/install/setup.bash"; done

sec "Python libraries the new programs need"
python3 - <<'PY'
import importlib
for name, need in (('numpy', 'everything'), ('scipy', 'navigator'), ('cv2', 'localizer_report picture'),
                   ('matplotlib', 'nav_sim picture only'), ('rosbag2_py', 'reading recordings'), ('depthai', "teammate's camera script")):
    try:
        m = importlib.import_module(name)
        print('OK    %-11s %s' % (name, getattr(m, '__version__', '')))
    except Exception as e:
        print('LOOK  %-11s MISSING (%s) - needed for: %s' % (name, type(e).__name__, need))
PY

sec "ROS packages (versions)"
dpkg-query -W -f='INFO  ${Package} ${Version}\n' 'ros-jazzy-nav2-*' ros-jazzy-robot-localization ros-jazzy-diagnostic-updater \
  ros-jazzy-depthai-ros-driver ros-jazzy-slam-toolbox ros-jazzy-foxglove-bridge ros-jazzy-ackermann-msgs 2>/dev/null | grep -v ' $'

sec "Programs broken by the 3 Dec upgrade (missing diagnostic_updater symbol)"
check_lib() {   # name, file
  [ -e "$2" ] || { info "$1: file not found ($2)"; return; }
  if ldd -r "$2" 2>&1 | grep -q 'undefined symbol.*diagnostic_updater'; then look "$1 is BROKEN (still needs rebuilding or upgrading)"; else ok "$1 loads"; fi
}
check_lib "filter (ekf_node)" "$(ros2 pkg prefix robot_localization 2>/dev/null)/lib/robot_localization/ekf_node"
mux=$(find /home/projects/sensor2_ws/install /home/projects/ros2_ws/install -type f -name 'ackermann_mux' 2>/dev/null | head -1)
check_lib "drive mux (ackermann_mux)" "${mux:-/nonexistent/ackermann_mux}"
cam=$(find "$(ros2 pkg prefix depthai_ros_driver 2>/dev/null)/lib" -maxdepth 1 -name 'libdepthai_ros_driver*.so' 2>/dev/null | head -1)
check_lib "camera driver (depthai_ros_driver)" "${cam:-/nonexistent/libdepthai_ros_driver.so}"

sec "Drive mux inputs (the navigator uses 'navigation' on topic drive)"
m=$(find /home/projects -path '*/install/*' -prune -o -type f -name '*mux*.yaml' -print 2>/dev/null | head -3)
for f in $m; do info "$f"; grep -n -E 'topic *:|priority *:|timeout *:' "$f" | sed 's/^/        /'; done

sec "New files in place"
for f in /home/projects/final_project/fusion/gps_check.py /home/projects/final_project/fusion/gps_to_map_new.py \
         /home/projects/final_project/navigator/nav_core.py /home/projects/final_project/navigator/navigator_node.py; do
  [ -e "$f" ] && info "there:   $f" || info "not yet: $f"
done

sec "Teammates' camera and cost-map work"
find /home/projects /root /home 2>/dev/null -xdev \( -name 'oak_rgbd_test.py' -o -name '*.blob' -o -name '*costmap*.yaml' -o -name '*nav2*.yaml' \
  -o -name '*costmap*.launch.py' -o -name '*planner*.launch.py' \) -not -path '*/install/*' -not -path '*/build/*' \
  -not -path '/opt/*' -printf 'INFO  %TY-%Tm-%Td %9s  %p\n' 2>/dev/null | sort | tail -25

sec "Recordings (/home/projects/bags)"
for b in /home/projects/bags/*/; do
  [ -f "$b/metadata.yaml" ] || continue
  ns=$(grep -m1 -A1 'duration:' "$b/metadata.yaml" | grep -o '[0-9]\{6,\}' | head -1)
  printf 'INFO  %6s  %5s s  %s\n' "$(du -sh "$b" | cut -f1)" "$(( ${ns:-0} / 1000000000 ))" "$(basename "$b")"
done
info "total: $(du -sh /home/projects/bags 2>/dev/null | cut -f1)"

sec "Is the car's launch running right now?"
n=$(timeout 8 ros2 topic list 2>/dev/null | wc -l)
if [ "${n:-0}" -gt 5 ]; then
  info "$n topics. The ones today's work needs:"
  for t in /scan /scan_filtered /odometry/local /odometry/map /slam/pose /fix /imu/data /map /teleop /drive /ackermann_cmd \
           /oak/stereo/image_raw /oak/rgb/image_raw; do
    timeout 8 ros2 topic list 2>/dev/null | grep -qx "$t" && echo "        there    $t" || echo "        missing  $t"
  done
else
  info "no launch running (fine: this check does not need one)"
fi
