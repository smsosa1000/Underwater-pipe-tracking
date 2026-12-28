import cv2
import numpy as np
from common import clean_frames, test_frames, psnr, montage, save


def denoise(img, method="median"):
    if method == "median":
        return cv2.medianBlur(img, 3)
    if method == "bilateral":
        return cv2.bilateralFilter(img, 7, 40, 7)
    return cv2.GaussianBlur(img, (5, 5), 0)


def dehaze(img, strength=1.0):
    s = img.astype(np.float32)
    kernel = np.ones((15, 15), np.uint8)
    dark = cv2.erode(img.min(axis=2), kernel)
    n = max(1, dark.size // 1000)
    A = s.reshape(-1, 3)[np.argsort(dark.ravel())[-n:]].mean(axis=0)
    t = 1 - 0.85 * strength * cv2.erode(np.clip(s / A, 0, 1).min(axis=2), kernel)
    t = np.clip(cv2.GaussianBlur(t, (0, 0), 8), 0.25, 1)[..., None]
    return np.clip((s - A) / t + A, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    clean = clean_frames(1)[0][1]
    noisy = clean.astype(np.float32) + rng.normal(0, 15, clean.shape)
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)
    spots = rng.random(clean.shape[:2])
    noisy[spots < 0.01] = 0
    noisy[spots > 0.99] = 255
    outs = [noisy] + [denoise(noisy, m) for m in ("median", "bilateral", "gaussian")]
    labels = ["noisy"] + [m for m in ("median", "bilateral", "gaussian")]
    for im, text in zip(outs, labels):
        print(f"{text}: PSNR {psnr(clean, im):.1f} dB")
    save("m4", "denoise.jpg", montage(outs, [f"{t} {psnr(clean, im):.1f} dB" for im, t in zip(outs, labels)], cols=2))
    images, labels = [], []
    for water, level in (("cloudy", 0.6), ("cloudy", 1.0), ("blue", 0.6), ("green", 0.6)):
        r, img = test_frames(1, water, level)[0]
        images += [img, denoise(dehaze(img), "bilateral")]
        labels += [f"{water} {level}", "dehazed + bilateral"]
    save("m4", "dehaze.jpg", montage(images, labels, cols=2))
    print("saved results/m4/denoise.jpg and dehaze.jpg")
