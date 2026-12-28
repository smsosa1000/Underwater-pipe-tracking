import os
import numpy as np
import cv2
from common import SAMPLE, read_csv, clean_frames, draw_line, montage, save
from m5_edges_lines import detect_pipe, edges

rows = [r for r in read_csv("ground_truth.csv") if r["valid"] == "1"]
angles = np.array([float(r["angle"]) for r in rows])
offsets = np.array([float(r["offset"]) for r in rows])
print("usable frames:", len(rows))
print(f"pipe angle from vertical (degrees): median {np.median(angles):.0f}, "
      f"10th percentile {np.percentile(angles, 10):.0f}, 90th percentile {np.percentile(angles, 90):.0f}")
print(f"frames with angle over 45: {np.mean(angles > 45):.0%}")
print(f"true pipe offset at the bottom row (px): median {np.median(offsets):.0f}, "
      f"frames where it falls inside the image: {np.mean(np.abs(offsets) < 320):.0%}")

images, labels = [], []
for stem, img in clean_frames(4):
    mask = cv2.imread(os.path.join(SAMPLE, "masks", stem + ".png"), 0)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    vis = img.copy()
    cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)
    result = detect_pipe(img)
    found = "no pipe" if result is None else f"x={result['x']:.0f}"
    images += [draw_line(vis, result), edges(img)]
    labels += [f"{stem[-7:]} green=true red=found ({found})", "canny edges"]
save("diagnose", "clean_frames.jpg", montage(images, labels, cols=2))
print("saved results/diagnose/clean_frames.jpg")
