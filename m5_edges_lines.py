
# =====================================================================
# PERSON 5 - EDGES AND LINE FINDING               (Lecture 6)
# File: m5_edges_lines.py      Start from: detect_pipe()
# ALSO OWNS: Git setup and integration (pull everyone's files, keep main.py working)
# =====================================================================
# TODO 5.1  Compare edge detectors on murky frames: Canny vs Sobel vs Prewitt
# TODO 5.2  Tune the Hough transform: threshold, minLineLength, maxLineGap
# TODO 5.3  Improve the line fit (cv2.fitLine) and the centerline offset
# TODO 5.4  Handle failures: what do you return when NO line is found?
# TODO 5.5  Report: tracking error (pixels) and success rate per edge method
# TODO 5.6  Create the GitHub repo, add .gitignore (data/), write main.py
def detect_pipe(img):
    """Return (x_at_bottom_row, edge_image). x is None if no pipe is found.
    offset for steering = x - image_width/2."""
    return None, np.zeros(img.shape[:2], np.uint8)  # TODO replace

