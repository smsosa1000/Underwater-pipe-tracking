
# =====================================================================
# PERSON 6 - SEGMENTATION                         (Lecture 9)
# File: m6_segmentation.py     (new - no starter code)
# =====================================================================
# TODO 6.1  Implement Otsu thresholding to separate the pipe from the seabed
# TODO 6.2  Implement K-means (K=2 or 3) on color or intensity
# TODO 6.3  Clean the mask: morphological opening and closing, keep the biggest region
# TODO 6.4  Fit a line through the pipe region and compute the SAME offset as Person 5
# TODO 6.5  Compare with Canny + Hough: which survives murk better? Plot both
# TODO 6.6  When real SubPipe masks are ready, compute IoU/Dice against them
def segment_pipe(img, method="otsu"):
    """method: 'otsu' | 'kmeans'. Return (x_at_bottom_row, mask). x None if not found."""
    return None, np.zeros(img.shape[:2], np.uint8)  # TODO replace
