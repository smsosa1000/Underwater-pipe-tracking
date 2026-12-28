import os
import sys
import time
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import SAMPLE, ground_truth, read_csv, pick_evenly, clean_frames, test_frames, draw_line, montage, save, result_path
from m2_water_type import estimate_water, gray_world
from m3_contrast import enhance_contrast, unsharp_mask
from m4_denoise_dehaze import denoise, dehaze
from m5_edges_lines import edges
from m6_segmentation import detect_pipe_ml, on_pipe
from m7_freq_compress import jpeg_compress

SUCCESS_PX = 25


def restore(img):
    stages = [("input", img)]
    water, murk = estimate_water(img)
    out = img
    if water != "clear":
        out = denoise(out, "median")
        stages.append(("denoised", out))
        if water in ("blue", "green"):
            out = gray_world(out)
            stages.append(("color", out))
        out = dehaze(out, murk)
        stages.append(("dehazed", out))
        out = denoise(out, "bilateral")
        stages.append(("cleaned", out))
        out = enhance_contrast(out, "clahe")
        stages.append(("contrast", out))
        out = unsharp_mask(out, 0.5)
        stages.append(("sharpened", out))
    return out, water, murk, stages


def process_image(img, name=None, archive=False):
    out, water, murk, stages = restore(img)
    result, mask = detect_pipe_ml(out, "restored")
    stages.append(("edges", edges(out)))
    stages.append(("mask", mask))
    stages.append(("detection", draw_line(out, result)))
    archive_info = None
    if archive:
        recon, ratio, p = jpeg_compress(out, 50)
        stages.append(("compressed", recon))
        archive_info = (ratio, p)
    if name:
        for i, (label, im) in enumerate(stages):
            save(f"pipeline/{name}", f"{i:02d}_{label}.jpg", im)
        labels = [f"{i}. {label}" for i, (label, _) in enumerate(stages)]
        save(f"pipeline/{name}", "all_stages.jpg", montage([im for _, im in stages], labels, cols=3))
        print(f"{name}: water={water}, murk={murk:.2f}, pipe={'not found' if result is None else round(result['x'])}")
    return water, murk, result, archive_info


def demo():
    cases = [("clean", clean_frames(1)[0])]
    for water, level in (("blue", 0.8), ("cloudy", 1.0), ("green", 0.6)):
        r, img = test_frames(1, water, level)[0]
        cases.append((f"{water}_{level}", (r["stem"], img)))
    for name, (stem, img) in cases:
        process_image(img, f"{stem}_{name}", archive=True)
    print("saved results/pipeline/")


def run_experiment(limit=None):
    gt = ground_truth()
    rows = read_csv("test_set_index.csv")
    if limit:
        rows = pick_evenly(rows, limit)
    records, times = [], []
    for i, r in enumerate(rows):
        if i % 100 == 0:
            print(f"  experiment: {i}/{len(rows)} images", flush=True)
        img = cv2.imread(os.path.join(SAMPLE, "test_set", r["file"]))
        true_x = float(gt[r["stem"]]["x_bottom"])
        true_mask = cv2.imread(os.path.join(SAMPLE, "masks", r["stem"] + ".png"), 0)
        raw = detect_pipe_ml(img, "raw")[0]
        t0 = time.time()
        water, murk, result, _ = process_image(img)
        times.append(time.time() - t0)
        records.append(dict(
            water=r["water"], level=float(r["level"]), predicted=water,
            raw_ok=int(raw is not None and abs(raw["x"] - true_x) < SUCCESS_PX),
            adaptive_ok=int(result is not None and abs(result["x"] - true_x) < SUCCESS_PX),
            raw_mid=int(on_pipe(raw, true_mask)), adaptive_mid=int(on_pipe(result, true_mask))))
    levels = sorted({x["level"] for x in records})
    waters = sorted({x["water"] for x in records})
    metrics = (("raw_ok", "adaptive_ok", f"line within {SUCCESS_PX} px at bottom row"),
               ("raw_mid", "adaptive_mid", "line crosses the true pipe at mid-height"))
    fig, axs = plt.subplots(2, len(waters), figsize=(4.5 * len(waters), 7), sharey=True)
    for row, (raw_key, ada_key, title) in enumerate(metrics):
        print(f"\n{title}:")
        print(f"{'water':8}{'level':>6}{'raw':>8}{'adaptive':>10}")
        for ax, wt in zip(axs[row], waters):
            raw_rate, ada_rate = [], []
            for lv in levels:
                cell = [x for x in records if x["water"] == wt and x["level"] == lv]
                raw_rate.append(np.mean([x[raw_key] for x in cell]))
                ada_rate.append(np.mean([x[ada_key] for x in cell]))
                print(f"{wt:8}{lv:6.1f}{raw_rate[-1]:8.0%}{ada_rate[-1]:10.0%}")
            ax.plot(levels, raw_rate, marker="o", label="no correction")
            ax.plot(levels, ada_rate, marker="o", label="adaptive")
            ax.set_title(f"{wt} water")
            ax.set_xlabel("murkiness level")
            ax.grid(alpha=0.3)
        axs[row][0].set_ylabel(title, fontsize=8)
    axs[0][0].legend()
    plt.tight_layout()
    plt.savefig(result_path("", "tracking_vs_murkiness.png"), dpi=120)
    plt.close()
    for raw_key, ada_key, title in metrics:
        print(f"overall {title}: no correction {np.mean([x[raw_key] for x in records]):.0%}, "
              f"adaptive {np.mean([x[ada_key] for x in records]):.0%}")
    acc = np.mean([x["predicted"] == x["water"] for x in records])
    print(f"\nwater type accuracy: {acc:.0%}")
    print(f"average time per image: {np.mean(times) * 1000:.0f} ms")
    print("saved results/tracking_vs_murkiness.png")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("demo", "all"):
        demo()
    if mode in ("experiment", "all"):
        run_experiment(int(sys.argv[2]) if len(sys.argv) > 2 else None)
