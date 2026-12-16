# One object a task phase addresses, by the field that names it
string KEY_OBJECT=object    # grasp: object
string KEY_FRAME=frame      # reach: frame, <object> or <object>/<link>
string KEY_TARGET=target    # goto: target that names an object
string KEY_SUBJECT=subject  # named in until, stop, conditions or ref
string key                  # one of the KEY_ constants
string name                 # authored name in the scenario
string link                 # link within the object, empty for the root
string frame                # TF frame of map -> frame, env prefix included
