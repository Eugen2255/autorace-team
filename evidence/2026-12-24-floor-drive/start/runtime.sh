source ~/robocar_env.sh
# The model of the course has the C1 lidar turned by 180 degrees. Ours is an STL-19P. It looks ahead and
# is turned by 2 degrees (.037) to the left, as measured by the recordings of the drives.
exec ros2 launch robocar_runtime bringup.launch.py ap_estimator_verified:=true laser_rpy:='0 0 0.037'
