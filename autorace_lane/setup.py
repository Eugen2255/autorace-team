from setuptools import setup

package_name = "autorace_lane"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/config", ["config/lane_detector.yaml"]),
        (f"share/{package_name}/launch", ["launch/lane_detector.launch.py"]),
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
            "inspect_frames = autorace_lane.inspect_frames:main",
        ],
    },
)
