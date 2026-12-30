"""Images for the vision-language model and for the rating page: whole image and crop, object outlined in red."""
import cv2
import numpy as np


def outline(img, mask, thickness):
    """red line just outside the mask, so that it does not cover small objects"""
    m = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=thickness)
    lines, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = img.copy()
    cv2.drawContours(out, lines, -1, (255, 255, 255), thickness + 2)
    cv2.drawContours(out, lines, -1, (0, 0, 255), thickness)
    return out


def full_view(img, mask):
    return outline(img, mask, 3)


def crop_view(img, mask, margin=0.6, min_side=64, out_side=512):
    """square around the object, `margin` of its size on each side, enlarged to at least out_side pixels"""
    y, x = np.where(mask > 0)
    half = max(np.ptp(x) + 1, np.ptp(y) + 1, min_side) * (0.5 + margin)
    cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
    x0, x1 = int(max(cx - half, 0)), int(min(cx + half, img.shape[1]))
    y0, y1 = int(max(cy - half, 0)), int(min(cy + half, img.shape[0]))
    c, m = img[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    s = out_side / max(c.shape[:2])
    if s > 1:
        c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        m = cv2.resize(m, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_NEAREST)
    return outline(c, m, 2)
