import math
from common import test_frames, clean_frames, draw_line, save
import cv2

FOV_DEG = 60
STEP_CM = 15
MAX_TURN = 30


def steering_command(result, width):
    if result is None:
        return None
    f = (width / 2) / math.tan(math.radians(FOV_DEG / 2))
    turn = math.degrees(math.atan((result["x"] - width / 2) / f))
    turn = max(-MAX_TURN, min(MAX_TURN, turn))
    return round(turn, 1), STEP_CM


def describe(cmd):
    if cmd is None:
        return "NO PIPE - STOP"
    side = "right" if cmd[0] > 0 else "left"
    return f"turn {side} {abs(cmd[0])} deg, forward {cmd[1]} cm"


if __name__ == "__main__":
    import main
    frames = [("clean", clean_frames(1)[0][1])]
    for water, level in (("cloudy", 0.6), ("blue", 0.8), ("green", 1.0)):
        frames.append((f"{water} {level}", test_frames(1, water, level)[0][1]))
    for name, img in frames:
        water, murk, result, _ = main.process_image(img)
        text = describe(steering_command(result, img.shape[1]))
        print(f"{name}: {text}")
        out = draw_line(img, result)
        cv2.putText(out, text, (10, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        save("m8", name.replace(" ", "_") + ".jpg", out)
    print("saved results/m8/")
