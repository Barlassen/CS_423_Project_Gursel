"""M1: contour baseline.

Edges -> morphological closing -> largest convex contour -> 4 vertices.
Closed outlines that a quadrilateral fits well are preferred; open edge
chains and finally a rotated bounding box are the fallbacks.

Two thresholds control most of the behaviour and are the ones we tune:

canny_high
    Upper Canny threshold (the lower one is fixed at half of it, the usual
    2:1 ratio). It decides which gradients can start an edge, so it trades
    missing a low-contrast page border against picking up background texture.
close_size
    Side of the square kernel used to close the edge map. It bridges gaps in
    the page border (glare, fingers, slight blur); too large and the page
    merges with nearby clutter.
"""
from __future__ import annotations

import cv2
import numpy as np

from docloc_core.api import order_corners


class ContourM1:
    name = "M1-contour"

    def __init__(
        self,
        canny_high: float = 100.0,
        close_size: int = 5,
        working_size: int = 640,
        blur_size: int = 5,
        min_area_frac: float = 0.05,
        max_area_frac: float = 0.98,
        min_fill: float = 0.97,
    ):
        self.canny_high = float(canny_high)
        self.close_size = int(close_size)
        self.working_size = int(working_size)
        self.blur_size = int(blur_size)
        self.min_area_frac = float(min_area_frac)
        self.max_area_frac = float(max_area_frac)
        self.min_fill = float(min_fill)

    def edge_map(self, gray: np.ndarray) -> np.ndarray:
        if self.blur_size > 1:
            gray = cv2.GaussianBlur(gray, (self.blur_size, self.blur_size), 0)
        edges = cv2.Canny(gray, self.canny_high / 2, self.canny_high)
        if self.close_size > 1:
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (self.close_size, self.close_size))
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        return edges

    def predict(self, image_bgr: np.ndarray) -> np.ndarray | None:
        h, w = image_bgr.shape[:2]
        scale = min(1.0, self.working_size / max(h, w))
        small = image_bgr
        if scale < 1.0:
            small = cv2.resize(image_bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        gray = small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        quad = self._find_quad(self.edge_map(gray))
        if quad is None:
            return None
        # Map back from the working resolution to input pixels.
        return order_corners(quad / scale)

    def _find_quad(self, edges: np.ndarray) -> np.ndarray | None:
        # RETR_LIST also returns hole contours. When clutter touches the page,
        # the outer contour of the page border includes it, but the inner one
        # (the page interior) stays clean.
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        img_area = edges.shape[0] * edges.shape[1]
        min_area = self.min_area_frac * img_area
        max_area = self.max_area_frac * img_area

        hulls = [cv2.convexHull(c) for c in contours]
        cand = [(c, hl) for c, hl in zip(contours, hulls) if min_area <= cv2.contourArea(hl) <= max_area]
        cand.sort(key=lambda ch: cv2.contourArea(ch[1]), reverse=True)

        # First choice: a closed outline that a quadrilateral explains well.
        # The quad must cover most of the hull (no spur cut off at a corner)
        # and the contour must fill most of the quad (a closed region, not
        # open chains or a page with clutter attached to one side).
        for contour, hull in cand:
            quad = _approx_quad(hull)
            if quad is None:
                continue
            quad_area = cv2.contourArea(quad)
            if (quad_area >= self.min_fill * cv2.contourArea(hull)
                    and cv2.contourArea(contour) >= self.min_fill * quad_area):
                return quad

        # Border broken into open edge chains: their contour area is near zero,
        # so use the convex hull of the largest chain directly.
        for _, hull in cand:
            quad = _approx_quad(hull)
            if quad is not None:
                return quad

        if not cand:
            return None
        # Nothing simplifies to four vertices: rotated bounding box of the largest hull.
        return cv2.boxPoints(cv2.minAreaRect(cand[0][1])).astype(np.float32)


def _approx_quad(hull: np.ndarray) -> np.ndarray | None:
    perimeter = cv2.arcLength(hull, True)
    for frac in np.arange(0.01, 0.105, 0.005):
        approx = cv2.approxPolyDP(hull, frac * perimeter, True)
        if len(approx) < 4:
            break
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32)
    return None
