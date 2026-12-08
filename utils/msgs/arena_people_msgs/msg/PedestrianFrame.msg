# Every pedestrian of one roster tick as parallel arrays, row i is one ped

std_msgs/Header header
uint32[] id
string[] name
string[] agent_type
string[] model_uri
float64[] position            # N x 3, x y z
float64[] orientation         # N x 4, x y z w
float64[] linear              # N x 3, twist linear
float64[] angular             # N x 3, twist angular
uint8[] animation_state       # Pedestrian.IDLE..THREATENING
float32[] gait_phase
float32[] gait_cadence
float32[] radius
int32[] interaction_id        # -1 = none
uint8[] interaction_type
string[] joints               # body_rotations joint order, shared by all peds
float32[] body_rotations      # N x len(joints) x 4, local x y z w, NaN = stance
float32[] body_root_offset    # N x 3
uint32[] driven_offset        # N + 1, ped i owns driven_*[off[i]:off[i+1]]
string[] driven_name
float64[] driven_position
uint32[] gesture_ped          # owning ped row per gesture
string[] gesture_slot
float64[] gesture_at          # K x 3
string[] gesture_clip
string[] gesture_hand
bool[] gesture_render_pose_override
string[] device_kind          # N, empty = no device
uint32[] device_offset        # N + 1, ped i owns device_footprint rows
float32[] device_footprint    # M x 3, x y z
