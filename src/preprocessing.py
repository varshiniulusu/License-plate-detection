import cv2
import numpy as np


def enhance(crop):
    if crop is None or crop.size == 0:
        raise ValueError("Empty plate crop")
    scale = min(4, 96 / max(1, crop.shape[0]))
    size = tuple(max(1, round(v * scale)) for v in crop.shape[:2][::-1])
    gray = cv2.cvtColor(cv2.resize(crop, size, interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 50, 150)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
        quad = cv2.approxPolyDP(contour, .025 * cv2.arcLength(contour, True), True)
        if len(quad) == 4 and cv2.isContourConvex(quad) and cv2.contourArea(quad) > gray.size * .55:
            points = quad.reshape(4, 2).astype("float32")
            left, right = np.split(points[np.argsort(points[:, 0])], 2)
            tl, bl = left[np.argsort(left[:, 1])]
            tr, br = right[np.argsort(right[:, 1])]
            w, h = size
            dst = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
            gray = cv2.warpPerspective(gray, cv2.getPerspectiveTransform(np.float32([tl,tr,br,bl]), dst), size)
            break
    gray = cv2.createCLAHE(2, (8, 8)).apply(cv2.medianBlur(gray, 3))
    sharp = cv2.addWeighted(gray, 1.6, cv2.GaussianBlur(gray, (3, 3), 0), -.6, 0)
    return sharp, cv2.adaptiveThreshold(sharp, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                        cv2.THRESH_BINARY, 21, 7)

