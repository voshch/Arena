# The active task phase of a robot, with the objects it addresses
std_msgs/Header header      # sim time stamp, frame_id the parent of each frame
string episode              # episode id
int32 phase                 # phase index in the episode, -1 when none runs
string kind                 # phase kind, hold for a hold, empty when none
string task                 # task id of the phase's request, empty without
string target               # followed pedestrian, named reach pose or gesture
string instance             # arm mount of a reach or gesture, empty: only one
float64 yaw_tolerance       # rad at the goal, NaN: heading not judged
bool has_goal               # whether goal is set
geometry_msgs/Pose goal     # goto pose or follow standoff, scenario frame
string world                # world of the episode
string scenario             # scenario file, empty without one
float64 occluder_height     # m, lowest blocking object top, NaN: walls only
string ref                  # the phase's ref as JSON, empty without one
PhaseObject[] objects       # objects the phase addresses
