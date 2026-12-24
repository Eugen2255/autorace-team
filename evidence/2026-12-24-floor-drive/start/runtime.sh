source ~/robocar_env.sh
# The model of the course has the C1 lidar turned by 180 degrees. Ours is an STL-19P and looks straight ahead.
exec ros2 launch robocar_runtime bringup.launch.py ap_estimator_verified:=true laser_rpy:='0 0 0'
