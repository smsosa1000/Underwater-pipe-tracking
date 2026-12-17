
# =====================================================================
# PERSON 3 - CONTRAST AND SHARPENING              (Lectures 3, 4, 7)
# File: m3_contrast.py         Start from: clahe_bgr()
# =====================================================================
# TODO 3.1  Implement contrast stretching (full-scale) by hand
# TODO 3.2  Implement histogram equalization (by hand, then compare with OpenCV)
# TODO 3.3  Use CLAHE; try different clipLimit and tile sizes
# TODO 3.4  Plot histograms before/after for each method
# TODO 3.5  Show one case where plain equalization amplifies noise and CLAHE does not
# TODO 3.6  Implement unsharp masking: g = f + k*(f - blur(f)); try several k
# TODO 3.7  Report which method gives the best tracking success
def enhance_contrast(img, method="clahe"):
    """method: 'stretch' | 'hist_eq' | 'clahe'."""
    return img.copy()  # TODO replace


def unsharp_mask(img, k=1.0):
    return img.copy()  # TODO replace

