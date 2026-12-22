"""Lidar returns from the roadworks blocks for a robot at a known place."""

import math

import numpy as np

from autorace_lane.landmarks import BLOCK_HALF_M
from autorace_lane.roadworks import to_local


def from_local(points, x, y, yaw):
    """Points given in a frame with the stated pose, in the parent frame."""
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return points @ np.array([[cosine, sine], [-sine, cosine]]) + (x, y)


def lidar_hits(place, centres, rays=450, noise_m=.008):
    """Point where each ray meets the first block, in the robot frame."""
    angles = (np.arange(rays) + .5) * math.tau / rays
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    ranges = np.full(rays, np.inf)
    for centre in centres:
        one = (centre - BLOCK_HALF_M - place[:2]) / directions
        two = (centre + BLOCK_HALF_M - place[:2]) / directions
        entry, leave = np.minimum(one, two).max(axis=1), np.maximum(one, two).min(axis=1)
        met = (entry <= leave) & (entry > 0)
        ranges[met] = np.minimum(ranges[met], entry[met])
    met = np.isfinite(ranges)
    noise = np.random.default_rng(1).normal(0, noise_m, np.count_nonzero(met))
    return to_local(place[:2] + (ranges[met] + noise)[:, None] * directions[met], *place)
