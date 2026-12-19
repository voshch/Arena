"""The shared Gazebo bridge rows that render_restamp relays."""

from arena_runtime.sim.gazebo_simulator.robot_bridge import BridgeConfiguration, MappingDirection, _TopicMapping


def test_each_output_is_bridged_onto_its_world_topic_and_relayed_back():
    camera = _TopicMapping(gz_topic='/model/env_0/jackal/camera/image', ros_topic='jackal/camera/image', ros_type='sensor_msgs/msg/Image', gz_type='gz.msgs.Image', direction=MappingDirection.GZ_TO_ROS)
    scan = _TopicMapping(gz_topic='/model/env_0/jackal/scan', ros_topic='jackal/scan', ros_type='sensor_msgs/msg/LaserScan', gz_type='gz.msgs.LaserScan', direction=MappingDirection.GZ_TO_ROS)
    relayed, rows = BridgeConfiguration([camera, scan]).restamped()
    assert relayed.as_remappings() == [('/model/env_0/jackal/camera/image', 'jackal/camera/image/world'), ('/model/env_0/jackal/scan', 'jackal/scan/world')]
    assert relayed.as_args() == BridgeConfiguration([camera, scan]).as_args()
    assert rows == ['jackal/camera/image/world|jackal/camera/image|sensor_msgs/msg/Image', 'jackal/scan/world|jackal/scan|sensor_msgs/msg/LaserScan']
