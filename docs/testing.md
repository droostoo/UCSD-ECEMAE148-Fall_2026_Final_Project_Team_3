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

