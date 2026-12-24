"""Would the controller take saved pictures for a covered lens? edges.py FOLDER...

Prints the share of sharp edges in the emptiest pictures of each folder (PNG or JPG). Below
MIN_EDGE_SHARE of autorace_lane/camera_guard.py the robot stops.
"""

from pathlib import Path
import sys

from autorace_lane.camera_guard import MIN_EDGE_SHARE, edge_share
import cv2


for folder in sys.argv[1:]:
    shares = []
    for path in sorted(Path(folder).iterdir()):
        picture = cv2.imread(str(path)) if path.suffix in (".png", ".jpg") else None
        if picture is not None:
            shares.append((edge_share(picture.reshape(picture.shape[0], -1)), path.name))
    shares.sort()
    print(f"{folder}: {len(shares)} pictures, the robot stops below {100 * MIN_EDGE_SHARE:.0f} %")
    for share, name in shares[:3]:
        print(f"   {100 * share:5.1f} %  {name}")
