import cv2
import numpy as np
from common import ground_truth, test_frames, draw_line, montage, save

MAX_ANGLE = 45


def edges(img, method="canny"):
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    if method == "canny":
        m = float(np.median(gray))
        return cv2.Canny(gray, int(max(5, 0.5 * m)), int(max(15, 1.2 * m)))
    g = gray.astype(np.float32)
    if method == "sobel":
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    else:
        k = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float32)
        gx, gy = cv2.filter2D(g, -1, k), cv2.filter2D(g, -1, k.T)
    mag = np.hypot(gx, gy)
    return ((mag > mag.mean() + 2 * mag.std()) * 255).astype(np.uint8)


def fit_line(pts, h):
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    if abs(vy) < 0.1:
        return None
    if vy > 0:
        vx, vy = -vx, -vy

    def x_at(y):
        return float(x0 + vx / vy * (y - y0))

    return {"x": x_at(h - 1), "mid": x_at(h // 2), "angle": float(np.degrees(np.arctan2(vx, -vy))),
            "top": (x_at(0), 0), "bottom": (x_at(h - 1), h - 1)}


def detect_pipe(img, method="canny"):
    h = img.shape[0]
    lines = cv2.HoughLinesP(edges(img, method), 1, np.pi / 180, 50, minLineLength=h // 4, maxLineGap=20)
    if lines is None:
        return None
    pts = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        if np.degrees(np.arctan2(abs(x2 - x1), abs(y2 - y1) + 1e-6)) < MAX_ANGLE:
            pts += [[x1, y1], [x2, y2]]
    if len(pts) < 4:
        return None
    return fit_line(np.array(pts, np.float32), h)


if __name__ == "__main__":
    from main import restore
    gt = ground_truth()
    for water, level in (("cloudy", 0.6), ("blue", 0.8)):
        r, raw = test_frames(1, water, level)[0]
        img = restore(raw)[0]
        true_x = float(gt[r["stem"]]["x_bottom"])
        raw_result = detect_pipe(raw)
        raw_text = "no pipe" if raw_result is None else f"{abs(raw_result['x'] - true_x):.0f} px"
        print(f"{water} {level} canny on raw image: {raw_text}")
        images, labels = [raw, img], [f"{water} {level} raw", "restored"]
        for method in ("canny", "sobel", "prewitt"):
            result = detect_pipe(img, method)
            err = "no pipe" if result is None else f"{abs(result['x'] - true_x):.0f} px"
            print(f"{water} {level} {method} on restored image: {err}")
            images += [edges(img, method), draw_line(img, result)]
            labels += [f"{method} edges", f"{method} line: {err}"]
        save("m5", f"{water}_{level}.jpg", montage(images, labels, cols=3))
    print("saved results/m5/")
