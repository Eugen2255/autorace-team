source ~/robocar_env.sh
export FASTRTPS_DEFAULT_PROFILES_FILE=/home/orangepi/autorace_ws/install/autorace_lane/share/autorace_lane/config/camera_buffer.xml
exec ros2 run v4l2_camera v4l2_camera_node --ros-args -r __node:=v4l2_camera -p video_device:=/dev/video0 -p pixel_format:=YUYV -p output_encoding:=rgb8 -p image_size:="[640, 480]" -r image_raw:=/camera/image_raw -r image_raw/compressed:=/camera/image_raw/compressed -r camera_info:=/camera/camera_info
