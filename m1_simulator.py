import os
import csv
import zlib
import shutil
import numpy as np
import cv2
from common import SAMPLE, read_csv, pick_evenly, clean_frames, montage, save

LEVELS = [0.2, 0.4, 0.6, 0.8, 1.0]
N_TESTSET = 60

WATER = {
    "blue": dict(beta=(0.25, 0.45, 1.00), light=(170, 110, 25)),
    "green": dict(beta=(0.60, 0.30, 0.90), light=(70, 150, 70)),
    "cloudy": dict(beta=(0.90, 0.90, 0.90), light=(185, 190, 190)),
}


def simulate_water(img, wtype, level, seed=0):
    if level <= 0:
        return img.copy()
    rng = np.random.default_rng(seed)
    h = img.shape[0]
    p = WATER[wtype]
    J = img.astype(np.float32)
    beta = np.array(p["beta"], np.float32) * level * 2.0
    d = (0.4 + 1.0 * (1 - np.arange(h) / h))[:, None, None]
    t = np.exp(-beta[None, None, :] * d)
    B = np.array(p["light"], np.float32)[None, None, :]
    I = J * t + B * (1 - t)
    k = 2 * int(level * 3) + 1
    if k > 1:
        I = cv2.GaussianBlur(I, (k, k), 0)
    I += rng.normal(0, 2 + 6 * level, I.shape)
    return np.clip(I, 0, 255).astype(np.uint8)


def build_test_set():
    rows = read_csv("ground_truth.csv")
    stems = [r["stem"] for r in rows if r["split"] == "test" and r["valid"] == "1"]
    out_dir = os.path.join(SAMPLE, "test_set")
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir)
    index = []
    for stem in pick_evenly(stems, N_TESTSET):
        img = cv2.imread(os.path.join(SAMPLE, "images", stem + ".jpg"))
        for wt in WATER:
            for lv in LEVELS:
                seed = zlib.crc32(f"{stem}{wt}{lv}".encode())
                name = f"{stem}_{wt}_{lv}.jpg"
                cv2.imwrite(os.path.join(out_dir, name), simulate_water(img, wt, lv, seed),
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                index.append(dict(file=name, stem=stem, water=wt, level=lv))
    with open(os.path.join(SAMPLE, "test_set_index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "stem", "water", "level"])
        w.writeheader()
        w.writerows(index)
    print("test images written:", len(index))


def save_grid():
    stem, img = clean_frames(1)[0]
    images, labels = [], []
    for wt in WATER:
        images.append(img)
        labels.append("clean")
        for lv in LEVELS:
            images.append(simulate_water(img, wt, lv, 0))
            labels.append(f"{wt} {lv}")
    save("m1", "water_grid.jpg", montage(images, labels, cols=len(LEVELS) + 1, cell=(320, 180)))
    print("saved results/m1/water_grid.jpg")


if __name__ == "__main__":
    build_test_set()
    save_grid()
