"""Offline regression on EBUiidec8. No ROS, controller, camera or motor access."""
import sys
from pathlib import Path

import numpy as np
import nav_core as nc


def main(folder):
    with np.load(Path(folder) / 'layers.npz') as data:
        origin = data['origin']
        cost = data['cost'].astype(float).T
        cell = float(data['resolution'])
    car = nc.Car()
    car.v_top = 0.3
    speed = car.v_top * (1 - 0.6 * np.clip(cost, 0, 100) / 65)
    speed[(cost >= 65) | (cost < 0)] = 0
    m = nc.Map(speed, cell, car)
    end = np.array([3.7594, 4.4138]) - origin
    earlier = np.array([3.6528, 1.0629]) - origin
    assert nc.route(m, end, end) is None
    assert nc.route(m, end, end, grid=cell) is not None
    assert nc.route(m, [-0.01, 1.], end) is None
    assert nc.plan(m, end, np.array([2.93198463, 7.29744072]) - origin)[0] is None
    for goal in ([5.4365446, 6.90120547], [4.8774964, 6.07207032]):
        p, _ = nc.plan(m, end, goal - origin)
        assert p is not None, 'expected a fine-grid path'
        reason = nc.entry_error(m, p, end, np.deg2rad(106.01))
        assert reason == 'predicted entry lacks clearance', reason
        print('Rejected', goal, reason)
    goal = np.array([4.47215951, 3.94884005]) - origin
    p, _ = nc.plan(m, earlier, goal)
    assert p is not None and abs(p.length - 3) < 0.01
    assert np.linalg.norm(p.xy[-1] - goal) < 0.01
    assert nc.entry_error(m, p, earlier, np.deg2rad(74.15)) is None
    assert nc.entry_error(m, p, earlier + [0.5, 0], np.deg2rad(74.15))
    print('PASS: offline EBU regression, earlier virtual pose, %.2f m' % p.length)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O to enable checks')
    main(sys.argv[1] if len(sys.argv) > 1 else '/home/projects/maps/EBUiidec8')
