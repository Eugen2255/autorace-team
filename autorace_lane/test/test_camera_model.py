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


@pytest.mark.parametrize("ahead, left", [(.35, 0.), (.60, .12), (.22, -.08)])
def test_road_point_is_where_the_camera_sees_it(ahead, left):
    camera, aspect = CameraModel(lateral_m=.02), .75
    forward, side = ahead - camera.forward_m, left - camera.lateral_m
    sine, cosine = math.sin(camera.pitch_rad), math.cos(camera.pitch_rad)
    depth = forward * cosine + camera.height_m * sine
    down = (camera.height_m * cosine - forward * sine) / depth
    u = .5 - side / depth * camera.focal_width_ratio
    v = .5 + down * camera.focal_width_ratio / aspect
    assert camera.road_point(u, v, aspect) == pytest.approx((ahead, left))


def test_nothing_above_the_horizon_is_on_the_road():
    assert CameraModel().road_point(.5, .2, .75) is None


@pytest.mark.parametrize("change", [
    {"height_m": 0.}, {"focal_width_ratio": -1.}, {"pitch_rad": 0.},
    {"pitch_rad": math.pi / 2}, {"forward_m": math.nan},
])
def test_rejects_impossible_cameras(change):
    with pytest.raises(ValueError):
        CameraModel(**change)
