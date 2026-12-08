navigator v2 - 2026-12-07
v2: navigator_node reads /scan_filtered (the car's own body removed) instead of /scan; added car_limits.py
and car_check.sh. nav_core, nav_sim, terrain_profile and terrain_sim are unchanged from v1.
NOTHING HERE HAS RUN ON THE CAR. No calibrated value is changed; nothing in fusion/ is touched.

FILES
  nav_core.py        the navigator's thinking (numpy + scipy, no ROS): quickest route on a cost map,
                     widened into racing lines, speed plan, path follower, speed + steering -> motor
                     ERPM and servo position, and a simulated car to try it on.
  nav_sim.py         runs nav_core on seven made-up campus maps. Table, PASS/FAIL, stress test, nav_sim.png.
  navigator_node.py  the ROS 2 node that will run it on the car. NOT YET RUN. Preview-only by default
                     (publishes to /drive_preview, which nothing listens to) until started with drive:=true.
  terrain_profile.py ramps, curbs, stairs up, drops and stairs down from one depth picture (numpy, no ROS).
                     Tested on simulated depth only.
  terrain_sim.py     a made-up depth camera with the car's mount, and 18 test cases for terrain_profile.
  car_limits.py      reads a recording of launches, stops and a circle; prints the car's real acceleration,
                     braking and grip, and the values to give the navigator. --selftest runs anywhere.
                     Its recording reader follows gps_check.py's (which ran on the car) but has not itself run there.
  car_check.sh       READ-ONLY readiness check for the Pi and the container. Run on the Pi host. Not yet run there.

RUN (Mac or the car's container; needs python3 with numpy and scipy, matplotlib for the picture)
  python3 nav_sim.py                 about 15 s; writes nav_sim.png beside it
  python3 nav_sim.py --seeds 6       repeats every drive with 6 sets of errors
  python3 terrain_sim.py --show
These scripts open no network connection and write nothing except nav_sim.png in the folder they run from.

FIRST GUESSES TO REPLACE WITH MEASUREMENTS (class Car in nav_core.py)
  radius 0.30 m      half the car's width plus a margin
  a_acc 2.5, a_brake 3.5, a_lat 3.0 m/s2      acceleration, braking, sideways grip
  steer_rate, speed_lag                       how fast the servo and motor respond
  ground speeds in nav_sim.py (pavement 4.0, grass 1.2 m/s)
  terrain_profile: ground_seen_to 2.6 m (how far the camera reliably sees flat ground), step_min 4 cm,
  drop_min 6 cm (what the car can actually take)

KNOWN LIMITS
  - The route is planned by position only, not heading: a goal behind the car needs a turn-around the
    planner does not make. plan(raw=...) accepts a route from another planner (Nav2's Hybrid A*) for that.
  - Planning time on this laptop-class machine: 80 m route about 1.5 s, 450 m about 25 s. The Pi will be slower.
  - After a stop for something that does not move, it waits. It does not plan a way round yet.
  - A sudden position jump (SLAM or GPS correcting) of 0.3 m or more next to a narrow gap makes it stop
    and wait there. Safe, but stuck: it needs the live map to re-plan.
  - terrain_profile needs every row of the depth picture (decimate columns only) and is not connected
    to the cost map yet.
