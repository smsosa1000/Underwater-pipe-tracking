
# =====================================================================
# PERSON 4 - DENOISING AND DEHAZING               (Lecture 5, morphology)
# File: m4_denoise_dehaze.py   Start from: dehaze(), medianBlur/bilateralFilter use
# =====================================================================
# TODO 4.1  Compare median, bilateral and Gaussian filters on noisy test frames
#           (use PSNR against the clean frame)
# TODO 4.2  Improve dehaze() (Dark Channel Prior): tune omega, the patch size,
#           and the transmission map
# TODO 4.3  KNOWN PROBLEM TO FIX: the adaptive pipeline is WORSE than raw in
#           nearly clear water (level 0.2). Make dehazing weaker or skip it
#           when the murk is low. Show the before/after numbers.
# TODO 4.4  Keep it FAST: it must run on a Raspberry Pi. Time your function (ms/frame)
def denoise(img, method="median"):
    """method: 'median' | 'bilateral' | 'gaussian'."""
    return img.copy()  # TODO replace


def dehaze(img, omega=0.85):
    return img.copy()  # TODO replace
