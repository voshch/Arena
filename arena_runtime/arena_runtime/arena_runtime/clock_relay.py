"""Forward `/gz/clock` to `/clock`: a stamp gz repeats (it republishes its clock
every loop iteration, paused ones included, so a repeat ends a step request), a
stamp `_GAP_NS` past the last one forwarded, and a stamp behind it."""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from rosgraph_msgs.msg import Clock

_CLOCK_QOS = QoSProfile(
    depth=1,
    reliability=QoSReliabilityPolicy.BEST_EFFORT,
    durability=QoSDurabilityPolicy.VOLATILE,
    history=QoSHistoryPolicy.KEEP_LAST,
)
_GAP_NS = 50_000_000


class ClockRelay(Node):
    def __init__(self) -> None:
        super().__init__('clock_relay')
        self._last: int | None = None
        self._sent: int | None = None
        self._pub = self.create_publisher(Clock, '/clock', _CLOCK_QOS)
        self.create_subscription(Clock, '/gz/clock', self._on_clock, _CLOCK_QOS)

    def _on_clock(self, msg: Clock) -> None:
        stamp = msg.clock.sec * 1_000_000_000 + msg.clock.nanosec
        held, self._last = stamp == self._last, stamp
        if stamp == self._sent:
            return
        if self._sent is None or held or not 0 < stamp - self._sent < _GAP_NS:
            self._sent = stamp
            self._pub.publish(msg)


def main() -> None:
    rclpy.init()
    node = ClockRelay()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
