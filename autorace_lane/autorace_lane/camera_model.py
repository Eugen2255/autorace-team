"""Pose and focal length of the forward camera, shared by every camera check."""

from dataclasses import dataclass, fields
import math


@dataclass(frozen=True)
class CameraModel:
    """Pinhole camera above a flat road; defaults are the 2026 simulator's robocar."""

    height_m: float = .103  # optical centre above the road
    forward_m: float = .065  # ahead of base_link
    lateral_m: float = -.00567  # to the left of base_link
    pitch_rad: float = .20  # downward tilt
    focal_width_ratio: float = .318535  # fx / image width, from camera_info

    def __post_init__(self):
        if not all(math.isfinite(getattr(self, field.name)) for field in fields(self)):
            raise ValueError("Camera parameters must be finite")
        if self.height_m <= 0 or self.focal_width_ratio <= 0 or not 0 < self.pitch_rad < math.pi / 2:
            raise ValueError("Camera height, focal ratio and downward pitch must be positive")

    def road_point(self, u, v, aspect):
        """Road point (metres ahead and to the left of base_link) seen at the image fractions u, v.

        aspect is the image height / width. Return None at or above the horizon.
        """
        down = (v - .5) * aspect / self.focal_width_ratio
        sine, cosine = math.sin(self.pitch_rad), math.cos(self.pitch_rad)
        drop = sine + down * cosine
        if drop <= 0:
            return None
        depth = self.height_m / drop
        return (self.forward_m + depth * (cosine - down * sine),
                self.lateral_m - depth * (u - .5) / self.focal_width_ratio)

    def axis_at(self, v, aspect):
        """Image fraction u at which the road in the row v lies on the axis of the robot."""
        down = (v - .5) * aspect / self.focal_width_ratio
        drop = max(0., math.sin(self.pitch_rad) + down * math.cos(self.pitch_rad))
        return .5 + self.lateral_m * self.focal_width_ratio * drop / self.height_m


# ROS parameter name for each CameraModel field; the lane detector uses the same names.
CAMERA_PARAMETERS = {
    "camera_height_m": "height_m",
    "camera_forward_m": "forward_m",
    "camera_lateral_m": "lateral_m",
    "camera_pitch_rad": "pitch_rad",
    "camera_focal_width_ratio": "focal_width_ratio",
}


def declare_camera(node):
    """Declare the read-only camera parameters on a node and return the model."""
    from rcl_interfaces.msg import ParameterDescriptor

    defaults = CameraModel()
    read_only = ParameterDescriptor(read_only=True)
    return CameraModel(**{
        field: node.declare_parameter(name, getattr(defaults, field), descriptor=read_only).value
        for name, field in CAMERA_PARAMETERS.items()
    })
