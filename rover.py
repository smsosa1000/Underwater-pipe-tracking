import sys
import time
import cv2
import main
from common import save, draw_line
from m1_simulator import simulate_water
from m5_edges_lines import detect_pipe
from m8_steering import steering_command, describe

try:
    from gpiozero import Motor
except ImportError:
    Motor = None

LEFT_PINS = (18, 19)
RIGHT_PINS = (12, 13)
POWER = 0.6
TURN_RATE = 90.0
SPEED = 20.0
SIMULATE = None


class Rover:
    def __init__(self, dry):
        self.dry = dry or Motor is None
        if self.dry:
            print("DRY RUN: motors are not used")
        else:
            self.left = Motor(forward=LEFT_PINS[0], backward=LEFT_PINS[1])
            self.right = Motor(forward=RIGHT_PINS[0], backward=RIGHT_PINS[1])

    def drive(self, left, right, seconds):
        if self.dry:
            print(f"  motors left={left:+.1f} right={right:+.1f} for {seconds:.1f} s")
            return
        self.left.value = left
        self.right.value = right
        time.sleep(seconds)
        self.stop()

    def stop(self):
        if not self.dry:
            self.left.stop()
            self.right.stop()

    def turn(self, degrees):
        sign = 1 if degrees > 0 else -1
        self.drive(POWER * sign, -POWER * sign, abs(degrees) / TURN_RATE)

    def forward(self, cm):
        self.drive(POWER, POWER, cm / SPEED)


def run(dry):
    rover = Rover(dry)
    cam = cv2.VideoCapture(0)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    try:
        while True:
            input("Press Enter to take a photo and move (Ctrl+C to quit) ")
            ok, frame = cam.read()
            if not ok:
                print("camera error")
                continue
            frame = cv2.resize(frame, (640, 360))
            if SIMULATE:
                frame = simulate_water(frame, SIMULATE[0], SIMULATE[1])
                result = main.process_image(frame)[2]
            else:
                result = detect_pipe(frame)
            cmd = steering_command(result, frame.shape[1])
            print(describe(cmd))
            save("rover", "last.jpg", draw_line(frame, result))
            if cmd is not None:
                rover.turn(cmd[0])
                rover.forward(cmd[1])
    except KeyboardInterrupt:
        print("stopped")
    finally:
        rover.stop()
        cam.release()


if __name__ == "__main__":
    run("dry" in sys.argv)