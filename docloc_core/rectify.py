"""Page rectification from four corners."""
from __future__ import annotations

import cv2
import numpy as np


def _side_ratio(c: np.ndarray) -> float:
    width = 0.5 * (np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3]))
    height = 0.5 * (np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1]))
    return float(width / max(height, 1e-6))


def estimate_aspect_ratio(corners, image_size) -> float:
    """Width / height of the real page seen as the quad `corners` (TL, TR, BR, BL).

    Uses the single-view method of Zhang and He (2007, "Whiteboard scanning and
    image enhancement"): assume square pixels and the principal point at the
    image center, estimate the focal length from the quad, then measure the two
    page sides in the camera frame. When the focal length cannot be recovered
    (opposite sides parallel in the image, or a degenerate quad) the ratio of
    mean side lengths is used instead.
    """
    c = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    w_img, h_img = image_size
    u0, v0 = w_img / 2.0, h_img / 2.0

    # Notation of the paper: m1 top-left, m2 top-right, m3 bottom-left, m4 bottom-right.
    m1, m2, m4, m3 = (np.append(p, 1.0) for p in c)
    den2 = np.dot(np.cross(m2, m4), m3)
    den3 = np.dot(np.cross(m3, m4), m2)
    if abs(den2) < 1e-12 or abs(den3) < 1e-12:
        return _side_ratio(c)
    k2 = np.dot(np.cross(m1, m4), m3) / den2
    k3 = np.dot(np.cross(m1, m4), m2) / den3
    n2 = k2 * m2 - m1
    n3 = k3 * m3 - m1

    denom = n2[2] * n3[2]
    if abs(denom) < 1e-12:
        return _side_ratio(c)
    f2 = -(
        n2[0] * n3[0] - (n2[0] * n3[2] + n2[2] * n3[0]) * u0 + n2[2] * n3[2] * u0 * u0
        + n2[1] * n3[1] - (n2[1] * n3[2] + n2[2] * n3[1]) * v0 + n2[2] * n3[2] * v0 * v0
    ) / denom
    if not np.isfinite(f2) or f2 <= 0:
        return _side_ratio(c)

    a_inv = np.linalg.inv(np.array([[np.sqrt(f2), 0, u0], [0, np.sqrt(f2), v0], [0, 0, 1.0]]))
    r2 = a_inv @ n2
    r3 = a_inv @ n3
    ratio = np.sqrt(np.dot(r2, r2) / np.dot(r3, r3))
    if not np.isfinite(ratio) or ratio <= 0:
        return _side_ratio(c)
    return float(ratio)


def warp_document(image: np.ndarray, corners, long_side: int = 1200) -> np.ndarray:
    """Warp the page inside `corners` (TL, TR, BR, BL) to a fronto-parallel view.

    The output keeps the estimated true aspect ratio of the page and its longer
    side has `long_side` pixels.
    """
    c = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    h_img, w_img = image.shape[:2]
    ratio = estimate_aspect_ratio(c, (w_img, h_img))
    if ratio >= 1:
        out_w, out_h = long_side, max(1, int(round(long_side / ratio)))
    else:
        out_w, out_h = max(1, int(round(long_side * ratio))), long_side

    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(c, dst)
    return cv2.warpPerspective(image, H, (out_w, out_h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
