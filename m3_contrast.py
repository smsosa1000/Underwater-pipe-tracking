import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import test_frames, montage, save, result_path


def enhance_contrast(img, method="clahe"):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l = lab[..., 0]
    if method == "stretch":
        lo, hi = np.percentile(l, (1, 99))
        l = np.clip((l.astype(np.float32) - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)
    elif method == "hist_eq":
        l = cv2.equalizeHist(l)
    else:
        l = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(l)
    lab[..., 0] = l
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def unsharp_mask(img, k=0.5):
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    return cv2.addWeighted(img, 1 + k, blur, -k, 0)


if __name__ == "__main__":
    for water, level in (("cloudy", 0.6), ("blue", 0.6)):
        r, img = test_frames(1, water, level)[0]
        name = f"{water}_{level}"
        outs = [img] + [enhance_contrast(img, m) for m in ("stretch", "hist_eq", "clahe")]
        outs.append(unsharp_mask(outs[3]))
        labels = ["original", "contrast stretch", "histogram equalization", "CLAHE", "CLAHE + unsharp"]
        save("m3", f"{name}.jpg", montage(outs, labels, cols=3))
        fig, axs = plt.subplots(1, 4, figsize=(14, 3), sharey=True)
        for ax, im, title in zip(axs, outs[:4], labels[:4]):
            ax.hist(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).ravel(), 64, color="gray")
            ax.set_title(title)
        plt.tight_layout()
        plt.savefig(result_path("m3", f"{name}_histograms.png"), dpi=100)
        plt.close()
        print("saved results/m3/", name)
