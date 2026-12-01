import math

import pytest

from autorace_lane.controller import PControl


@pytest.mark.parametrize(
    "center_x, enabled, expected_linear, expected_angular",
    [
        (0.35, True, 0.10, 0.30),
        (0.65, True, 0.10, -0.30),
        (0.5, True, 0.10, 0.0),
        (0.0, True, 0.10, 0.65),
        (1.0, True, 0.10, -0.65),
        (0.35, False, 0.0, 0.0),
        (None, True, 0.0, 0.0),
        (math.nan, True, 0.0, 0.0),
        (1.01, True, 0.0, 0.0),
    ],
)
def test_p_command(center_x, enabled, expected_linear, expected_angular):
    assert PControl().velocities(center_x, enabled) == pytest.approx(
        (expected_linear, expected_angular)
    )
