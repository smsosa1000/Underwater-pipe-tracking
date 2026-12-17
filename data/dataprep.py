import os
import csv
import zipfile
import numpy as np
import cv2

ZIP_PATH = r"C:\Datasets\SubPipeMini.zip"
OUT_DIR = os.path.join("data", "sample")
N_SAMPLE = 300
OUT_W, OUT_H = 640, 360
TRAIN_FRACTION = 0.7
BASE = "SubPipeMini/DATA/"


def decode(z, name, flag):
    return cv2.imdecode(np.frombuffer(z.read(name), np.uint8), flag)


def centerline(mask):
    h = mask.shape[0]
    n, lab, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.nonzero(lab == k)
    if len(xs) < 50:
        return None
    pts = np.column_stack([xs[::3], ys[::3]]).astype(np.float32)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    angle = float(np.degrees(np.arctan2(abs(vx), abs(vy))))
    x_bottom = float(x0 + vx / vy * (h - 1 - y0)) if abs(vy) > 0.1 else float("nan")
    return x_bottom, angle, len(xs) / mask.size


def main():
    z = zipfile.ZipFile(ZIP_PATH)
    names = set(z.namelist())

    pairs = []
    for n in names:
        if n.startswith(BASE + "Segmentation/") and n.endswith("_label.png"):
            stem = n.split("/")[-1][:-len("_label.png")]
            for img_name in (BASE + "Segmentation/" + stem + ".jpg", BASE + "Cam0_images/" + stem + ".jpg"):
                if img_name in names:
                    pairs.append((stem, img_name, n))
                    break
    pairs.sort(key=lambda p: float(p[0]))

    idx = np.unique(np.linspace(0, len(pairs) - 1, min(N_SAMPLE, len(pairs))).astype(int))
    chosen = [pairs[i] for i in idx]
    n_train = int(len(chosen) * TRAIN_FRACTION)

    os.makedirs(os.path.join(OUT_DIR, "images"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "masks"), exist_ok=True)

    rows = []
    for i, (stem, img_name, lbl_name) in enumerate(chosen):
        img = decode(z, img_name, cv2.IMREAD_COLOR)
        lbl = decode(z, lbl_name, cv2.IMREAD_COLOR)
        if img is None or lbl is None:
            continue
        img = cv2.resize(img, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
        lbl = cv2.resize(lbl, (OUT_W, OUT_H), interpolation=cv2.INTER_NEAREST)
        mask = ((lbl.max(axis=2) > 64) * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(OUT_DIR, "images", stem + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(os.path.join(OUT_DIR, "masks", stem + ".png"), mask)

        split = "train" if i < n_train else "test"
        gt = centerline(mask)
        if gt is None:
            rows.append(dict(stem=stem, split=split, x_bottom="", offset="", angle="", area="", valid=0))
            continue
        x_bottom, angle, area = gt
        valid = int(area >= 0.02 and np.isfinite(x_bottom))
        rows.append(dict(stem=stem, split=split,
                         x_bottom=round(x_bottom, 1) if np.isfinite(x_bottom) else "",
                         offset=round(x_bottom - OUT_W / 2, 1) if np.isfinite(x_bottom) else "",
                         angle=round(angle, 1), area=round(area, 3), valid=valid))

    with open(os.path.join(OUT_DIR, "ground_truth.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print("frames saved:", len(rows), "| usable:", sum(r["valid"] for r in rows))


if __name__ == "__main__":
    main()
