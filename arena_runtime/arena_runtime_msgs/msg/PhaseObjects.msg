# The objects the active task phase of a robot addresses
std_msgs/Header header      # sim time stamp, frame_id the parent of each frame
string episode              # episode id
int32 phase                 # phase index in the episode, -1 when none runs
string kind                 # phase kind, empty when none runs
PhaseObject[] objects       # objects the phase addresses
