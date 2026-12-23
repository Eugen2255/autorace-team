"""ardupilot_msgs/Status carried in sensor_msgs/Joy."""

from sensor_msgs.msg import Joy as Status


def field(index):
    def read(message):
        return message.buttons[index]

    def write(message, value):
        buttons = list(message.buttons) or [0] * 4
        buttons[index] = int(value)
        message.buttons = buttons

    return property(read, write)


for number, name in enumerate(("vehicle_type", "armed", "mode", "flying")):
    setattr(Status, name, field(number))
Status.failsafe = property(lambda message: [])
