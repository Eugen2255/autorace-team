from types import SimpleNamespace
from unittest.mock import Mock

from rclpy.parameter import Parameter
from std_msgs.msg import Bool

from autorace_lane.enable_switch import EnableSwitch


class Controller:
    def __init__(self, enabled, waits=False):
        self.enabled = enabled
        self.add_on_set_parameters_callback = self.create_subscription = Mock()
        self.declare_parameter = Mock(return_value=SimpleNamespace(value=waits))
        self.get_logger = Mock()
        self.switch = EnableSwitch(self)

    def get_parameter(self, name):
        assert name == "enabled"
        return SimpleNamespace(value=self.enabled)

    def set_parameters(self, parameters):
        switch = getattr(self, "switch", None)
        if switch is None:  # still being created, the callback is there already
            self.enabled = parameters[0].value
            return None
        result = switch.check(parameters)
        if result.successful:
            self.enabled = parameters[0].value
        return [result]

    def enable(self):
        return self.set_parameters([Parameter("enabled", value=True)])[0]


def test_released_safety_does_not_start_the_robot_again():
    controller = Controller(enabled=True)
    controller.switch.on_motors(Bool(data=False))
    assert not controller.enabled
    controller.switch.on_motors(Bool(data=True))
    assert not controller.enabled
    assert controller.enable().successful
    assert controller.enabled


def test_robot_is_not_enabled_while_safety_is_on():
    controller = Controller(enabled=False)
    controller.switch.on_motors(Bool(data=False))
    result = controller.enable()
    assert not result.successful and "Safety" in result.reason and "silent" in result.reason
    assert not controller.enabled


def test_robot_is_not_enabled_before_the_autopilot_has_reported():
    controller = Controller(enabled=True, waits=True)
    assert not controller.enabled
    result = controller.enable()
    assert not result.successful and "not reported" in result.reason
    controller.switch.on_motors(Bool(data=True))
    assert controller.enable().successful


def test_end_of_the_run_is_noticed_even_if_it_is_enabled_again():
    controller = Controller(enabled=True)
    assert not controller.switch.take_end()
    controller.set_parameters([Parameter("enabled", value=False)])
    controller.enable()
    assert controller.switch.take_end()
    assert not controller.switch.take_end()


def test_without_an_autopilot_the_parameter_works_as_usual():
    assert Controller(enabled=False).enable().successful


def test_enabling_after_the_run_has_come_to_its_end_begins_a_new_one():
    controller = Controller(enabled=True)
    assert controller.enable().successful
    assert not controller.switch.take_end()  # in the middle of a run it changes nothing
    controller.switch.is_over = True
    assert not controller.switch.take_end()
    controller.enable()
    assert controller.switch.take_end()
    controller.enable()
    assert not controller.switch.take_end()
