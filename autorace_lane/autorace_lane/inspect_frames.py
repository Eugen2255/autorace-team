"""Run the detector on a directory of PNG fixtures."""

import argparse
from pathlib import Path

import cv2
import yaml

from .detector import DetectorConfig, detect, overlay


# lane_detector node parameters that are not detector settings.
NODE_ONLY_PARAMETERS = {"image_topic", "imu_topic", "use_sim_time"}


def detector_config(params):
    """Build detector settings from the lane_detector ROS parameter mapping."""
    return DetectorConfig(**{
        key: value for key, value in params.items() if key not in NODE_ONLY_PARAMETERS
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path, help="Directory containing input PNG files")
    parser.add_argument("--output", type=Path, required=True, help="Directory outside the inputs")
    parser.add_argument("--params-file", type=Path, help="Same parameter YAML used by ROS")
    args = parser.parse_args()

    frames = sorted(args.frames.glob("*.png"))
    if not frames:
        parser.error(f"No PNG files in {args.frames}")
    if args.output.resolve().is_relative_to(args.frames.resolve()):
        parser.error("Choose an output directory outside the input fixtures")

    config = DetectorConfig()
    if args.params_file:
        with args.params_file.open() as stream:
            params = yaml.safe_load(stream)["lane_detector"]["ros__parameters"]
        config = detector_config(params)

    args.output.mkdir(parents=True, exist_ok=True)
    for path in frames:
        bgr = cv2.imread(str(path))
        if bgr is None:
            parser.error(f"Could not read {path}")
        result = detect(bgr, config)
        for name, image in (
            ("overlay", overlay(bgr, result, config)),
            ("yellow", result.yellow_mask),
            ("white", result.white_mask),
        ):
            destination = args.output / f"{path.stem}-{name}.png"
            if not cv2.imwrite(str(destination), image):
                raise OSError(f"Could not write {destination}")
        position = ""
        if result.center is not None:
            x, y = result.center
            position = f" x={x:.1f}, y={y}"
        print(f"{path.name}: {result.reason}{position}")


if __name__ == "__main__":
    main()
