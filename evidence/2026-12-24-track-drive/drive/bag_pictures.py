"""Take the pictures of a drive out of its MCAP recording: bag_pictures.py FOLDER [HZ]. After the drive, while the robot stands.

FOLDER is that of the drive, its bag.txt names the recording. The pictures go to FOLDER/pictures as track_record.py saves
them (PNG, name = stamp in ms), where after_lap.py looks for them.
"""
import sys
from pathlib import Path
import cv2, numpy as np, rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage
folder, hz = Path(sys.argv[1]).expanduser(), float(sys.argv[2]) if len(sys.argv) > 2 else 8.
out = folder / "pictures"
if out.exists(): sys.exit(f"{out} is there already")
bag = rosbag2_py.SequentialReader()
bag.open(rosbag2_py.StorageOptions(uri=(folder / "bag.txt").read_text().strip(), storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
bag.set_filter(rosbag2_py.StorageFilter(topics=["/camera/image_raw/compressed"])); out.mkdir(); last = n = 0
while bag.has_next():
    m = deserialize_message(bag.read_next()[1], CompressedImage); t = m.header.stamp.sec * 1000 + m.header.stamp.nanosec // 1000000
    if t - last < 1000 / hz - 5: continue
    last = t; n += cv2.imwrite(str(out / f"{t}.png"), cv2.imdecode(np.frombuffer(m.data, np.uint8), cv2.IMREAD_COLOR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
print(n, "pictures in", out)
