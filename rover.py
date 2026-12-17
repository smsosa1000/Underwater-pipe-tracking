# settings (find by testing, do not guess):
#     TURN_RATE = degrees per second when spinning in place
#     SPEED = cm per second when driving forward

# function turn(deg):
#     if deg > 0: left wheels forward, right wheels backward
#     else:       left wheels backward, right wheels forward
#     wait abs(deg) / TURN_RATE seconds
#     stop all motors

# function forward(cm):
#     all wheels forward
#     wait cm / SPEED seconds
#     stop all motors