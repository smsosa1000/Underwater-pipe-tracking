import os
import zlib
import joblib
import numpy as np
import cv2
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from common import ROOT, SAMPLE, read_csv, pick_evenly, test_frames, clean_frames, montage, save
from m1_simulator import WATER, simulate_water

MODEL_PATH = os.path.join(ROOT, "data", "water_model.joblib")
TRAIN_LEVELS = [round(0.1 * i, 1) for i in range(1, 11)]
models = None


def features(img):
    s = cv2.resize(img, (160, 90))
    b, g, r = [float(s[..., i].mean()) for i in range(3)]
    dark = float(cv2.erode(s.min(axis=2), np.ones((7, 7), np.uint8)).mean())
    contrast = float(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY).std())
    return [b, g, r, r / g, b / g, dark, contrast]


def gray_world(img, max_gain=4.0):
    f = img.astype(np.float32)
    m = f.reshape(-1, 3).mean(axis=0)
    gain = np.clip(m.mean() / (m + 1e-6), 1 / max_gain, max_gain)
    return np.clip(f * gain, 0, 255).astype(np.uint8)


def train(n_frames=50):
    rows = [r for r in read_csv("ground_truth.csv") if r["split"] == "train" and r["valid"] == "1"]
    X, kinds, levels = [], [], []
    for r in pick_evenly(rows, n_frames):
        stem = r["stem"]
        img = cv2.imread(os.path.join(SAMPLE, "images", stem + ".jpg"))
        X.append(features(img))
        kinds.append("clear")
        levels.append(0.0)
        for wt in WATER:
            for lv in TRAIN_LEVELS:
                seed = zlib.crc32(f"train{stem}{wt}{lv}".encode())
                X.append(features(simulate_water(img, wt, lv, seed)))
                kinds.append(wt)
                levels.append(lv)
    clf = RandomForestClassifier(100, random_state=0).fit(X, kinds)
    reg = RandomForestRegressor(100, random_state=0).fit(X, levels)
    joblib.dump((clf, reg), MODEL_PATH)
    print("model trained on", len(X), "images")


def estimate_water(img):
    global models
    if models is None:
        if not os.path.exists(MODEL_PATH):
            train()
        models = joblib.load(MODEL_PATH)
    clf, reg = models
    f = [features(img)]
    return str(clf.predict(f)[0]), float(np.clip(reg.predict(f)[0], 0, 1))


if __name__ == "__main__":
    train()
    frames = [(r, img) for r, img in test_frames(10 ** 6)]
    correct = {wt: [0, 0] for wt in WATER}
    errors = []
    for r, img in frames:
        pred, murk = estimate_water(img)
        correct[r["water"]][0] += pred == r["water"]
        correct[r["water"]][1] += 1
        errors.append(abs(murk - float(r["level"])))
    for wt, (ok, n) in correct.items():
        print(f"{wt}: type accuracy {ok / n:.0%}")
    clean = clean_frames(20)
    ok = sum(estimate_water(img)[0] == "clear" for _, img in clean)
    print(f"clear frames recognised as clear: {ok}/{len(clean)}")
    print(f"murk level average error: {np.mean(errors):.2f}")
    images, labels = [], []
    for wt in ("blue", "green"):
        for r, img in test_frames(1, wt, 0.8):
            images += [img, gray_world(img)]
            labels += [f"{wt} 0.8 original", "gray-world"]
    save("m2", "gray_world.jpg", montage(images, labels, cols=2))
    print("saved results/m2/gray_world.jpg")
