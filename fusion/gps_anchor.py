#!/usr/bin/env python3
"""
gps_anchor.py - where a saved map lies on the Earth, from GPS fixes paired with positions on the map.  (new in v70)

A saved map (map_make.py) starts wherever its mapping drive started and faces whichever way the car faced;
GPS works in latitude and longitude. The ANCHOR is the turn and shift between the two, fitted from pairs
(latitude, longitude, map x, map y): GPS fixes taken where the car's position on the map was known.

Pairs come from two places, both kept in <map folder>/gps_pairs.npz:
    map_gps.py <map> <recording>   the mapping drive's own fixes against its corrected path (path.csv)
    lidar_fit.py, while driving    fixes taken while the LiDAR has the car firmly on the saved map
The anchor is fitted again from all of them and kept in <map folder>/gps_anchor.json.

What it is for: when the car is LOST on the saved map, a GPS fix + the anchor says roughly where it is,
and the LiDAR search looks only within that circle (every turn) instead of over the whole map.
GPS in the plaza missed by 4 to 6 m typically (8 Dec); the circle is made wide enough for that.

No ROS in here.
"""
import json
import math
import os

import numpy as np

EARTH_A = 6378137.0
EARTH_E2 = 6.69437999014e-3
MIN_PAIRS = 20          # fewer than this: no anchor
MIN_SPREAD = 8.0        # m: the pairs must spread at least this far (else the turn is not known)


def enu_factors(lat0_deg):
    """Metres per degree east and north at this latitude."""
    lat = math.radians(lat0_deg)
    s = math.sin(lat)
    w = math.sqrt(1.0 - EARTH_E2 * s * s)
    return math.radians(1.0) * EARTH_A / w * math.cos(lat), math.radians(1.0) * EARTH_A * (1.0 - EARTH_E2) / w ** 3


def to_enu(lat, lon, lat0, lon0):
    fe, fn = enu_factors(lat0)
    return np.column_stack([(np.asarray(lon, float) - lon0) * fe, (np.asarray(lat, float) - lat0) * fn])


def fit(pairs, keep_within=None, rounds=6):
    """pairs (n, 4): latitude, longitude, map x, map y. -> anchor dict, or None if too few / too bunched.
    A turn + shift (no scale) by least squares; fixes far off (GPS jumps near buildings) are dropped and the
    fit done again: each round keeps those within max(3 x the median miss, keep_within or 3 m)."""
    p = np.asarray(pairs, float).reshape(-1, 4)
    p = p[np.all(np.isfinite(p), axis=1)]
    if len(p) < MIN_PAIRS:
        return None
    lat0, lon0 = float(np.median(p[:, 0])), float(np.median(p[:, 1]))
    g = to_enu(p[:, 0], p[:, 1], lat0, lon0)
    m = p[:, 2:4]
    use = np.ones(len(p), bool)
    for _ in range(rounds):
        if use.sum() < MIN_PAIRS:
            return None
        gc, mc = g[use].mean(axis=0), m[use].mean(axis=0)
        a, b = g[use] - gc, m[use] - mc
        th = math.atan2(float(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])), float(np.sum(a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1])))
        c, s = math.cos(th), math.sin(th)
        t = mc - np.array([c * gc[0] - s * gc[1], s * gc[0] + c * gc[1]])
        pred = np.column_stack([c * g[:, 0] - s * g[:, 1], s * g[:, 0] + c * g[:, 1]]) + t
        miss = np.hypot(*(pred - m).T)
        new = miss <= max(3.0 * float(np.median(miss[use])), keep_within or 3.0)
        if np.array_equal(new, use):
            break
        use = new
    spread = float(np.sqrt(np.mean(np.sum((m[use] - m[use].mean(axis=0)) ** 2, axis=1))))
    if spread < MIN_SPREAD:
        return None
    rms = float(np.sqrt(np.mean(miss[use] ** 2)))
    turn_std = math.degrees(rms / max(spread * math.sqrt(use.sum()), 1e-6))
    return dict(lat0=lat0, lon0=lon0, turn_deg=math.degrees(th), tx=float(t[0]), ty=float(t[1]), rms=rms,
                typical_miss=float(np.median(miss[use])), pairs=int(len(p)), used=int(use.sum()), spread=spread,
                turn_std_deg=turn_std)


def to_map(anchor, lat, lon):
    """GPS -> map x, y (arrays or numbers)."""
    g = to_enu(np.atleast_1d(lat), np.atleast_1d(lon), anchor['lat0'], anchor['lon0'])
    th = math.radians(anchor['turn_deg'])
    c, s = math.cos(th), math.sin(th)
    out = np.column_stack([c * g[:, 0] - s * g[:, 1] + anchor['tx'], s * g[:, 0] + c * g[:, 1] + anchor['ty']])
    return out[0] if np.ndim(lat) == 0 else out


def radius(anchor, fix_std=None):
    """How wide a circle round a GPS fix the car is surely in (m): the anchor's own miss, made generous."""
    r = 2.5 * anchor['rms'] + 2.0
    if fix_std is not None and math.isfinite(fix_std):
        r = max(r, 2.0 * fix_std)
    return float(min(max(r, 8.0), 25.0))


def describe(anchor):
    if anchor is None:
        return 'no GPS anchor'
    return ('GPS anchor from %d fixes (%d used) spread over %.0f m: typical miss %.1f m, rms %.1f m, turn %.1f +- %.1f deg'
            % (anchor['pairs'], anchor['used'], anchor['spread'], anchor['typical_miss'], anchor['rms'],
               anchor['turn_deg'], anchor['turn_std_deg']))


def load_pairs(folder):
    path = os.path.join(folder, 'gps_pairs.npz')
    if not os.path.exists(path):
        return np.zeros((0, 4)), np.zeros(0, '<U16')
    d = np.load(path)
    return d['pairs'].reshape(-1, 4), d['source']


def save(folder, pairs, source):
    """All pairs -> gps_pairs.npz; their anchor -> gps_anchor.json (removed if they give none). -> anchor or None."""
    pairs = np.asarray(pairs, float).reshape(-1, 4)
    tmp = os.path.join(folder, 'gps_pairs.tmp.npz')
    np.savez(tmp, pairs=pairs, source=np.asarray(source, '<U16'))
    os.replace(tmp, os.path.join(folder, 'gps_pairs.npz'))
    anchor = fit(pairs)
    path = os.path.join(folder, 'gps_anchor.json')
    if anchor is None:
        if os.path.exists(path):
            os.replace(path, path + '.old')
        return None
    with open(path + '.tmp', 'w') as f:
        json.dump(anchor, f, indent=1)
    os.replace(path + '.tmp', path)
    return anchor


def load(folder):
    path = os.path.join(folder, 'gps_anchor.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)
