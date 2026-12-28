import os
import joblib
import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from common import ROOT, SAMPLE, read_csv, pick_evenly, ground_truth, test_frames, clean_frames, draw_line, montage, save
from m1_simulator import simulate_water
from m5_edges_lines import fit_line

VARIANTS = [("blue", 0.5), ("green", 0.5), ("cloudy", 0.5), ("blue", 0.9), ("green", 0.9), ("cloudy", 0.9)]
SMALL = (160, 90)
segmenters = {}


def flatten(img):
    f = img.astype(np.float32)
    return np.clip(f - cv2.GaussianBlur(f, (0, 0), 40) + 128, 0, 255).astype(np.uint8)


def candidates(img, method):
    img = flatten(img)
    if method == "otsu":
        gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        _, m = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return [m, 255 - m]
    small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2LAB), (320, 180)).reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, _ = cv2.kmeans(small, 2, None, criteria, 1, cv2.KMEANS_PP_CENTERS)
    labels = cv2.resize(labels.reshape(180, 320).astype(np.uint8), (img.shape[1], img.shape[0]),
                        interpolation=cv2.INTER_NEAREST)
    return [(labels == 0).astype(np.uint8) * 255, (labels == 1).astype(np.uint8) * 255]


def largest(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (lab == k).astype(np.uint8) * 255


def elongation(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        return 0.0
    ev = np.linalg.eigvalsh(np.cov(np.vstack([xs, ys])))
    return float(np.sqrt(ev[1] / max(ev[0], 1e-6)))


def mask_line(mask):
    rows = np.nonzero(mask.any(axis=1))[0]
    if len(rows) < 30:
        return None
    centers = np.array([np.nonzero(mask[y])[0].mean() for y in rows])
    return fit_line(np.column_stack([centers, rows]).astype(np.float32), mask.shape[0])


def on_pipe(result, true_mask):
    if result is None:
        return False
    x, y = int(round(result["mid"])), true_mask.shape[0] // 2
    return 0 <= x < true_mask.shape[1] and true_mask[y, x] > 0


def detect_pipe_seg(img, method="otsu"):
    best, best_e = None, 0.0
    for m in candidates(img, method):
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        c = largest(m)
        if c is not None and elongation(c) > best_e:
            best, best_e = c, elongation(c)
    if best is None:
        return None, np.zeros(img.shape[:2], np.uint8)
    return mask_line(best), best


def iou(a, b):
    a, b = a > 0, b > 0
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def pixel_features(img):
    s = cv2.resize(img, SMALL, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(s, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = lab[..., 0]
    maps = []
    for c in range(3):
        for sigma in (2, 8):
            maps.append(cv2.GaussianBlur(lab[..., c], (0, 0), sigma))
    mean = cv2.GaussianBlur(gray, (0, 0), 3)
    var = cv2.GaussianBlur(gray ** 2, (0, 0), 3) - mean ** 2
    maps.append(np.sqrt(np.maximum(var, 0)))
    maps.append(mean - cv2.GaussianBlur(gray, (0, 0), 25))
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    maps.append(cv2.GaussianBlur(np.abs(gx) + np.abs(gy), (0, 0), 3))
    return np.stack(maps, axis=-1).reshape(-1, len(maps))


def model_path(name):
    return os.path.join(ROOT, "data", f"seg_{name}.joblib")


def train_segmenter(name, n_frames=60):
    if name == "raw":
        def prep(im):
            return im
    else:
        from main import restore

        def prep(im):
            return restore(im)[0]
    rng = np.random.default_rng(0)
    rows = [r for r in read_csv("ground_truth.csv") if r["split"] == "train" and r["valid"] == "1"]
    X, y = [], []
    for r in pick_evenly(rows, n_frames):
        stem = r["stem"]
        img = cv2.imread(os.path.join(SAMPLE, "images", stem + ".jpg"))
        mask = cv2.resize(cv2.imread(os.path.join(SAMPLE, "masks", stem + ".png"), 0), SMALL,
                          interpolation=cv2.INTER_NEAREST).ravel() > 0
        variants = [img] + [simulate_water(img, w, lv, i) for i, (w, lv) in enumerate(VARIANTS)]
        for v in variants:
            f = pixel_features(prep(v))
            idx = rng.choice(len(f), 1500, replace=False)
            X.append(f[idx])
            y.append(mask[idx])
    model = RandomForestClassifier(60, max_depth=14, min_samples_leaf=5, class_weight="balanced",
                                   n_jobs=-1, random_state=0)
    model.fit(np.vstack(X), np.concatenate(y))
    joblib.dump(model, model_path(name))
    segmenters[name] = model
    print(f"segmenter '{name}' trained on {len(np.concatenate(y))} pixels")


def detect_pipe_ml(img, name="restored"):
    if name not in segmenters:
        if not os.path.exists(model_path(name)):
            train_segmenter(name)
        segmenters[name] = joblib.load(model_path(name))
    prob = segmenters[name].predict_proba(pixel_features(img))[:, 1].reshape(SMALL[1], SMALL[0])
    prob = cv2.resize(prob, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    mask = (prob > 0.5).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    comp = largest(mask)
    if comp is None:
        return None, np.zeros(img.shape[:2], np.uint8)
    if np.count_nonzero(comp) < 200:
        return None, comp
    return mask_line(comp), comp


if __name__ == "__main__":
    from main import restore
    train_segmenter("raw")
    train_segmenter("restored")
    gt = ground_truth()
    frames = test_frames(45)
    scores = {k: [] for k in ("otsu", "kmeans", "learned raw", "learned restored")}
    shown = 0
    for r, raw in frames:
        true_x = float(gt[r["stem"]]["x_bottom"])
        true_mask = cv2.imread(os.path.join(SAMPLE, "masks", r["stem"] + ".png"), 0)
        img = restore(raw)[0]
        found = {
            "otsu": detect_pipe_seg(img, "otsu"),
            "kmeans": detect_pipe_seg(img, "kmeans"),
            "learned raw": detect_pipe_ml(raw, "raw"),
            "learned restored": detect_pipe_ml(img, "restored"),
        }
        for k, (result, mask) in found.items():
            err = None if result is None else abs(result["x"] - true_x)
            scores[k].append((iou(mask, true_mask), err is not None and err < 25, on_pipe(result, true_mask)))
        if shown < 3 and (shown == 0 or r["level"] in ("0.6", "1.0")):
            images, labels = [raw, img], [f"{r['water']} {r['level']} raw", "restored"]
            for k, (result, mask) in found.items():
                images += [mask, draw_line(img, result)]
                labels += [f"{k} mask", f"{k} line"]
            save("m6", f"{r['water']}_{r['level']}.jpg", montage(images, labels, cols=4))
            shown += 1
    print(f"{'method':18}{'mean IoU':>10}{'bottom row <25px':>18}{'on pipe mid-height':>20}")
    for k, v in scores.items():
        print(f"{k:18}{np.mean([a[0] for a in v]):10.2f}{np.mean([a[1] for a in v]):18.0%}{np.mean([a[2] for a in v]):20.0%}")
    print("saved results/m6/")
