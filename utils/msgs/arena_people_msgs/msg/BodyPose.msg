# One pose of the Arena body rig (task_generator human BODY.md)

# Joint names of the rig, any subset, a missing joint keeps its stance
string[] joints
# Rotation of each joint relative to its parent, joints x 4, x y z w
float32[] rotations
# Root joint displacement from rest, body frame, m
geometry_msgs/Vector3 root_offset
