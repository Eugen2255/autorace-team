import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import time

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped,Twist,TwistStamped
from gz.msgs.pose_v_pb2 import Pose_V
from gz.transport import Node as GzNode
import rclpy
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy,QoSProfile,qos_profile_sensor_data
from rcl_interfaces.srv import GetParameters,SetParameters
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image
from std_msgs.msg import String

label=sys.argv[1]
record='bag' in sys.argv[2:]
dest=Path('/tmp/pr13-runs')/label
dest.mkdir(parents=True,exist_ok=False)
rclpy.init()
node=rclpy.create_node('pr13_course_trial')
data={'clock':0,'poses':[],'safe':[],'raw':[],'status':[],'centers':[]}
cv=CvBridge()

def time_ns(stamp):
    return stamp.sec*10**9+stamp.nanosec

def on_pose(msg):
    for m in msg.pose:
        if m.name!='robocar':
            continue
        q=m.orientation
        yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        pitch=math.asin(max(-1.,min(1.,2*(q.w*q.y-q.z*q.x))))
        data['poses'].append((m.header.stamp.sec*10**9+m.header.stamp.nsec,
                              m.position.x,m.position.y,m.position.z,yaw,pitch))

def on_center(msg):
    error=1.-2.*msg.point.x if math.isfinite(msg.point.x) else None
    data['centers'].append((data['clock'],time_ns(msg.header.stamp),error))

gz=GzNode()
gz.subscribe(Pose_V,'/model/robocar/pose',on_pose)
node.create_subscription(Clock,'/clock',lambda msg:data.update(clock=time_ns(msg.clock)),qos_profile_sensor_data)
node.create_subscription(PointStamped,'/lane_detector/center',on_center,qos_profile_sensor_data)
node.create_subscription(TwistStamped,'/cmd_vel',
    lambda msg:data['safe'].append((data['clock'],msg.twist.linear.x,msg.twist.angular.z)),qos_profile_sensor_data)
node.create_subscription(Twist,'/cmd_vel_raw',lambda msg:data['raw'].append((data['clock'],msg.linear.x,msg.angular.z)),qos_profile_sensor_data)
node.create_subscription(String,'/lane_guard/status',lambda msg:data['status'].append((data['clock'],msg.data)),
                         QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
node.create_subscription(Image,'/camera/image_raw',lambda msg:data.update(image=msg),qos_profile_sensor_data)
node.create_subscription(Image,'/lane_detector/debug_image',
    lambda msg:data.update(debug_image=msg),qos_profile_sensor_data)
toggle=node.create_client(SetParameters,'/lane_controller/set_parameters')
params=node.create_client(GetParameters,'/lane_controller/get_parameters')

def wait_for(check,label,timeout=22):
    end=time.monotonic()+timeout
    while not check():
        if time.monotonic()>=end:
            raise TimeoutError(f'{label}: pose={data["poses"][-2:]}, status={data["status"][-4:]}, '
                               f'center={data["centers"][-4:]}, cmd={data["safe"][-3:]}')
        rclpy.spin_once(node,timeout_sec=.06)

def enable(value):
    request=SetParameters.Request()
    request.parameters=[Parameter('enabled',value=value).to_parameter_msg()]
    call=toggle.call_async(request)
    wait_for(call.done,'enable command',7)
    assert call.result().results[0].successful

def capture(name):
    msg=data['image']
    assert cv2.imwrite(str(dest/f'{name}.png'),cv.imgmsg_to_cv2(msg,'bgr8'))
    debug = data.get('debug_image')
    if debug is not None and abs(time_ns(debug.header.stamp) - time_ns(msg.header.stamp)) <= 400_000_000:
        assert cv2.imwrite(str(dest / f'{name}.overlay.png'), cv.imgmsg_to_cv2(debug, 'bgr8'))
    return time_ns(msg.header.stamp)

def set_pose():
    result=subprocess.run(['gz','service','-s','/world/autorace_2026/set_pose/blocking','--reqtype','gz.msgs.Pose',
        '--reptype','gz.msgs.Boolean','--timeout','5000','--req',
        'name: "robocar" position: { x: 2.10 y: -0.84 z: 0.003 } orientation: { z: 0.70710678118655 w: 0.70710678118655 }'],
        check=True,capture_output=True,text=True,timeout=8)
    assert 'data: true' in result.stdout,result.stdout

recorder=None
recorder_log=None
try:
    wait_for(lambda:data['clock']>0 and data['poses'] and data['safe'] and data['status']
             and 'image' in data and toggle.service_is_ready() and params.service_is_ready(),'Gazebo and ROS ready')
    enable(False)
    set_pose()
    mark=data['clock']+600_000_000
    wait_for(lambda: data['poses'][-1][0]>mark and abs(data['poses'][-1][1]-2.1)<.01
          and abs(data['poses'][-1][2]+.84)<.01 and time_ns(data['image'].header.stamp)>mark,
          'settled start before the bumps')
    requested=GetParameters.Request()
    requested.names=['kp','ki','kd','speed_mps','max_angular_rps']
    future=params.call_async(requested)
    wait_for(future.done,'controller gains',7)
    settings=dict(zip(requested.names,[v.double_value for v in future.result().values]))
    print(label,settings,flush=True)
    if record:
        logfile=dest/'recorder.log'
        recorder_log=logfile.open('w')
        recorder=subprocess.Popen(['ros2','bag','record','--use-sim-time','-s','mcap',
          '--storage-preset-profile','zstd_fast','-o',str(dest/'course-bag'),'--topics',
          '/clock','/cmd_vel','/cmd_vel_raw','/odom','/scan','/imu','/lane_detector/center','/lane_guard/status'],
          stdout=recorder_log,stderr=subprocess.STDOUT,start_new_session=True)
        wait_for(lambda:'All requested topics are subscribed' in logfile.read_text() or recorder.poll() is not None,
                 'recorder prepared',10)
        assert recorder.poll() is None
    captures={'start':capture('start')}
    start=data['poses'][-1][0]
    print_mark=start
    last_move=data['poses'][-1]
    start_wall=time.monotonic()
    enable(True)
    while True:
        rclpy.spin_once(node,timeout_sec=.05)
        pose=data['poses'][-1]
        t,x,y,z,yaw,pitch=pose
        if math.hypot(x-last_move[1],y-last_move[2])>.02:
            last_move=pose
        if t-print_mark>=4_000_000_000:
            print_mark=t
            print(f'{(t-start)/1e9:.1f}, pos=({x:.3f},{y:.3f}), yaw={yaw:.2f}, pitch={pitch:.2f}, '
                  f'status={data["status"][-1][1]}, center={data["centers"][-1][2] if data["centers"] else None}',
                  flush=True)
        for name,when in [
            ('first-bump',abs(y+.47)<=.016 and x>1.70),('second-bump',abs(y-.21)<=.016 and x>1.70),
            ('enter-zigzag',x<=1.48 and y>=1.45),('zigzag-middle',x<=.84 and y>=1.20),
            ('zigzag-exit',x<=.30 and y>=1.35)]:
            if when and name not in captures:
                captures[name]=capture(name)
        if x<=.10 and 1.52<=y<=2.06 and abs(abs(yaw)-math.pi)<=.35:
            outcome='exit_reached'
            break
        if x<-.10 or x>2.55 or y>2.15 or y<-.97:
            outcome='left_expected_region'
            break
        if (data['status'][-1][1] not in ('forwarding','waiting_for_command')
                and t-last_move[0]>2_200_000_000):
            outcome=data['status'][-1][1]
            break
        if t-start>100_000_000_000 or time.monotonic()-start_wall>210:
            outcome='timeout'
            break
    cut=data['poses'][-1][0]
    enable(False)
    wait_for(lambda:data['poses'][-1][0]>cut+700_000_000 and data['safe'][-1][1:]==(0.,0.),
             'settled after disabling',12)
    captures['end']=capture('end')
    final=data['poses'][-1][0]
    def relative(rows):
        return [[round((t-start)/1e9,4),
                 *(round(x,6) if isinstance(x,float) else x for x in values)]
                for t,*values in rows if start<=t<=final]
    result=dict(label=label,outcome=outcome,settings=settings,disabled_t_s=(cut-start)/1e9,
                frames={key:round((value-start)/1e9,3) for key,value in captures.items()},
                **{key:relative(data[key]) for key in ('poses','safe','raw','status','centers')})
    (dest/'run.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
    print(outcome, len(result['poses']), data['poses'][-1][1:],flush=True)
finally:
    try:
        if toggle.service_is_ready():
            enable(False)
    finally:
        if recorder is not None and recorder.poll() is None:
            recorder.send_signal(signal.SIGINT)
            recorder.wait(timeout=16)
        if recorder_log:
            recorder_log.close()
        gz.unsubscribe('/model/robocar/pose')
        node.destroy_node()
        rclpy.shutdown()
