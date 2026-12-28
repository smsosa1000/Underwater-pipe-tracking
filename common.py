import os
import csv
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
SAMPLE = os.path.join(ROOT, "data", "sample")
RESULTS = os.path.join(ROOT, "results")


def result_path(folder, name):
    path = os.path.join(RESULTS, folder)
    os.makedirs(path, exist_ok=True)
    return os.path.join(path, name)


def save(folder, name, img):
    cv2.imwrite(result_path(folder, name), img)


def read_csv(name):
    with open(os.path.join(SAMPLE, name)) as f:
        return list(csv.DictReader(f))


def ground_truth():
    return {r["stem"]: r for r in read_csv("ground_truth.csv")}


def pick_evenly(items, n):
    idx = np.unique(np.linspace(0, len(items) - 1, min(n, len(items))).astype(int))
    return [items[i] for i in idx]


def clean_frames(n=3):
    rows = [r for r in read_csv("ground_truth.csv") if r["split"] == "test" and r["valid"] == "1"]
    return [(r["stem"], cv2.imread(os.path.join(SAMPLE, "images", r["stem"] + ".jpg")))
            for r in pick_evenly(rows, n)]


def test_frames(n=3, water=None, level=None):
    rows = [r for r in read_csv("test_set_index.csv")
            if (water is None or r["water"] == water) and (level is None or float(r["level"]) == level)]
    return [(r, cv2.imread(os.path.join(SAMPLE, "test_set", r["file"]))) for r in pick_evenly(rows, n)]


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255 ** 2 / mse))


def draw_line(img, result, color=(0, 0, 255)):
    out = img.copy()
    if result is not None:
        top = (int(result["top"][0]), int(result["top"][1]))
        bottom = (int(result["bottom"][0]), int(result["bottom"][1]))
        cv2.line(out, top, bottom, color, 3)
    return out


def montage(images, labels, cols=3, cell=(400, 225)):
    cells = []
    for im, text in zip(images, labels):
        c = cv2.resize(im, cell)
        if c.ndim == 2:
            c = cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)
        cv2.putText(c, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cells.append(c)
    while len(cells) % cols:
        cells.append(np.zeros_like(cells[0]))
    return np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)])
