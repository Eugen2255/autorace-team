import math

import pytest

from autorace_lane.camera_model import CAMERA_PARAMETERS, CameraModel
from autorace_lane.detector import DetectorConfig


def test_defaults_are_the_simulated_camera():
    camera = CameraModel()
    assert (camera.height_m, camera.forward_m, camera.lateral_m) == (.103, .065, -.00567)
    assert (camera.pitch_rad, camera.focal_width_ratio) == (.20, .318535)


def test_detector_reads_the_same_parameter_names():
    detector_fields = {field for field in DetectorConfig.__dataclass_fields__}
    shared = set(CAMERA_PARAMETERS) - {"camera_lateral_m"}
    assert shared <= detector_fields


@pytest.mark.parametrize("change", [
    {"height_m": 0.}, {"focal_width_ratio": -1.}, {"pitch_rad": 0.},
    {"pitch_rad": math.pi / 2}, {"forward_m": math.nan},
])
def test_rejects_impossible_cameras(change):
    with pytest.raises(ValueError):
        CameraModel(**change)
