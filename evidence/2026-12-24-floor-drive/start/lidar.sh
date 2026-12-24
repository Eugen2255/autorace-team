source ~/robocar_env.sh
exec ros2 run ldlidar_stl_ros2 ldlidar_stl_ros2_node --ros-args -p product_name:=LDLiDAR_LD19 -p port_name:=/dev/ttyS0 -p port_baudrate:=230400 -p topic_name:=scan -p frame_id:=laser_frame
