# repeat:
#     wait for key press
#     frame = camera.capture()
#     x_bottom = run_pipeline(frame)             # your existing pipeline
#     command = steering_command(x_bottom, width)

#     show frame with the detected line and the command on screen

#     if command is "NO PIPE":
#         stop and wait
#     else:
#         rover.turn(turn_deg)
#         rover.forward(STEP_CM)