# settings:
#     FOV_DEG = camera horizontal field of view   (check your camera, adjust later)
#     STEP_CM = how far to drive after each turn  (start small, like 15)

# function steering_command(x_bottom, image_width):
#     if x_bottom is None:
#         return "NO PIPE"                     # stop, do not guess

#     offset_px = x_bottom - image_width / 2   # + means pipe is to the right
#     f_px = (image_width / 2) / tan(FOV_DEG / 2)
#     turn_deg = degrees(atan(offset_px / f_px))

#     return turn_deg, STEP_CM                 # e.g. +12.0 deg right, 15 cm