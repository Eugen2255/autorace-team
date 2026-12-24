"""Require a stable lidar layout before committing to the slalom."""


def confirmed_path(votes):
    """Choose the middle of three consistent observations, never a single noisy fit.

    Each vote is a (side, fitted config) pair. A side without a fit can confirm
    the layout of the nominal course, but cannot move the turning points.
    """
    if len(votes) != 3 or len({side for side, _ in votes}) != 1:
        return None
    paths = [path for _, path in votes if path is not None]
    if len(paths) != 3:
        return None
    # The robot is stationary. Reject changes larger than the uncertainty
    # of the block survey, including discrepancies at the far end of the lane.
    for index in range(3):
        centres = [path.first_block_m + index * path.block_spacing_m for path in paths]
        if max(centres) - min(centres) > .05:
            return None
    return sorted(paths, key=lambda path: path.first_block_m)[1]
