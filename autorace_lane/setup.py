from setuptools import setup

package_name = "autorace_lane"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/config", [
            "config/lane_detector.yaml",
            "config/lane_guard.yaml",
            "config/lane_controller.yaml",
            "config/lane_turn.yaml",
            "config/lane_detector_2026.yaml",
            "config/lane_guard_2026.yaml",
            "config/start_brake_2026.yaml",
            "config/roadworks_2026.yaml",
            "config/parking_2026.yaml",
            "config/gate_finish_2026.yaml",
            "config/robocar_real.yaml",
        ]),
        (f"share/{package_name}/launch", [
            "launch/lane_detector.launch.py",
            "launch/lane_guard.launch.py",
            "launch/lane_follow.launch.py",
            "launch/lane_turn.launch.py",
            "launch/robocar_lane.launch.py",
            "launch/roadworks.launch.py",
            "launch/parking.launch.py",
            "launch/gate_finish.launch.py",
            "launch/autorace_lap.launch.py",
            "launch/robocar_real.launch.py",
        ]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="AutoRace team",
    maintainer_email="Eugen2255@users.noreply.github.com",
    description="Camera lane detection for the AutoRace team.",
    license="UNLICENSED",
    entry_points={
        "console_scripts": [
            "lane_detector = autorace_lane.node:main",
            "lane_guard = autorace_lane.guard:main",
            "lane_controller = autorace_lane.controller:main",
            "autorace_lap = autorace_lane.lap_node:main",
            "gate_finish = autorace_lane.gate_finish_node:main",
            "parking = autorace_lane.parking_node:main",
            "roadworks = autorace_lane.roadworks_node:main",
            "start_brake = autorace_lane.start_brake_node:main",
            "turn_controller = autorace_lane.turn_controller:main",
            "inspect_frames = autorace_lane.inspect_frames:main",
            "cmd_session = autorace_lane.cmd_session:main",
        ],
    },
)
