import zlib
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import clean_frames, test_frames, psnr, montage, save, result_path

Q = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99]], np.float32)


def fft_spectrum(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    spectrum = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))))
    return cv2.normalize(spectrum, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def highpass(img, d0=15):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l = lab[..., 0].astype(np.float32)
    h, w = l.shape
    v, u = np.ogrid[:h, :w]
    H = 1 - np.exp(-((u - w / 2) ** 2 + (v - h / 2) ** 2) / (2 * d0 ** 2))
    F = np.fft.fftshift(np.fft.fft2(l))
    out = np.fft.ifft2(np.fft.ifftshift(F * H)).real + l.mean()
    lab[..., 0] = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def jpeg_compress(img, quality=50):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = 5000 / quality if quality < 50 else 200 - 2 * quality
    q = np.clip(np.floor((Q * scale + 50) / 100), 1, 255)
    padded = cv2.copyMakeBorder(gray, 0, -h % 8, 0, -w % 8, cv2.BORDER_REPLICATE)
    coefs = np.zeros(padded.shape, np.int16)
    recon = np.zeros(padded.shape, np.float32)
    for y in range(0, padded.shape[0], 8):
        for x in range(0, padded.shape[1], 8):
            block = padded[y:y + 8, x:x + 8].astype(np.float32) - 128
            c = np.round(cv2.dct(block) / q)
            coefs[y:y + 8, x:x + 8] = c
            recon[y:y + 8, x:x + 8] = cv2.idct(c * q) + 128
    recon = np.clip(recon[:h, :w], 0, 255).astype(np.uint8)
    ratio = gray.size / len(zlib.compress(coefs.tobytes()))
    return recon, float(ratio), psnr(gray, recon)


if __name__ == "__main__":
    clean = clean_frames(1)[0][1]
    r, murky = test_frames(1, "cloudy", 0.6)[0]
    images = [clean, fft_spectrum(clean), highpass(clean), murky, fft_spectrum(murky), highpass(murky)]
    labels = ["clean", "clean spectrum", "clean high-pass", "cloudy 0.6", "spectrum", "high-pass"]
    save("m7", "frequency.jpg", montage(images, labels, cols=3))
    qualities = [10, 30, 50, 70, 90]
    ratios, psnrs, recons = [], [], []
    for qv in qualities:
        recon, ratio, p = jpeg_compress(clean, qv)
        recons.append(recon)
        ratios.append(ratio)
        psnrs.append(p)
        print(f"quality {qv}: compression ratio {ratio:.1f}x, PSNR {p:.1f} dB")
    save("m7", "compression.jpg", montage(recons, [f"Q{qv} {c:.1f}x {p:.1f} dB" for qv, c, p in zip(qualities, ratios, psnrs)], cols=3))
    plt.figure(figsize=(5, 4))
    plt.plot(ratios, psnrs, marker="o")
    plt.xlabel("compression ratio")
    plt.ylabel("PSNR (dB)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(result_path("m7", "ratio_vs_psnr.png"), dpi=100)
    plt.close()
    print("saved results/m7/")
