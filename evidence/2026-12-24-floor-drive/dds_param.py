"""Change one setting of the Pixhawk over ROS and read it back: dds_param.py NAME=VALUE. Refuses while it is armed."""
import sys
import time

import rclpy
from ardupilot_msgs.msg import Status
from rcl_interfaces.msg import Parameter, ParameterValue
from rcl_interfaces.srv import GetParameters, SetParameters
from rclpy.qos import qos_profile_sensor_data

name, value = sys.argv[1].split("=")
rclpy.init()
node, status = rclpy.create_node("dds_param"), []
node.create_subscription(Status, "/ap/status", status.append, qos_profile_sensor_data)
end = time.time() + 8
while time.time() < end and not status:
    rclpy.spin_once(node, timeout_sec=.1)
if not status or node.count_publishers("/ap/status") != 1:
    sys.exit("no status, or more than one Pixhawk in the domain")
if status[-1].armed:
    sys.exit("the Pixhawk is armed, nothing written")


def call(kind, service, request):
    client = node.create_client(kind, service)
    if not client.wait_for_service(timeout_sec=12.):
        sys.exit(service + " is not available")
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=8.)
    if not future.done():
        sys.exit(service + " did not answer")
    return future.result()


def read():
    v = call(GetParameters, "/ap/get_parameters", GetParameters.Request(names=[name])).values[0]
    if v.type not in (2, 3):
        sys.exit(name + " is not known to the Pixhawk")
    return v.type, v.integer_value if v.type == 2 else v.double_value


kind, before = read()
new = ParameterValue(type=2, integer_value=int(value)) if kind == 2 else ParameterValue(type=3, double_value=float(value))
answer = call(SetParameters, "/ap/set_parameters", SetParameters.Request(parameters=[Parameter(name=name, value=new)])).results[0]
after = read()[1]
print(f"{name}: was {before}, asked for {value}, accepted {answer.successful} {answer.reason}, now {after}")
sys.exit(0 if abs(after - float(value)) < 1e-6 else 1)
