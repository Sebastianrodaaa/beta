"""Route-colour hold segmentation."""
from dataclasses import dataclass

import cv2
import numpy as np

# OpenCV HSV ranges (H in 0..179) per route colour.
COLOURS = {
    "blue": [((92, 60, 40), (130, 255, 255))],
}


@dataclass
class Hold:
    mask: np.ndarray      # uint8 mask in segmentation resolution
    contour: np.ndarray   # Nx1x2 int, segmentation resolution
    anchor: tuple         # (x, y) interior point, segmentation resolution
    area: float           # fraction of the frame
    bbox: tuple           # x, y, w, h


def colour_mask(bgr, colour="blue"):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in COLOURS[colour]:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))


def segment(bgr, colour="blue", min_area=0.0015):
    """Return route holds in `bgr` sorted by area, largest first."""
    mask = colour_mask(bgr, colour)
    h, w = mask.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    holds = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA] / (h * w)
        if area < min_area:
            continue
        m = (labels == i).astype(np.uint8)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dist = cv2.distanceTransform(m, cv2.DIST_L2, 3)
        y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
        holds.append(Hold(m, max(contours, key=cv2.contourArea), (float(x), float(y)), float(area),
                          tuple(int(v) for v in stats[i, :4])))
    return sorted(holds, key=lambda hd: -hd.area)
