"""Localization metrics: Jaccard index (document frame and image frame) and corner error.

A prediction of None means "no document found": JI is 0, corner error is NaN
and the frame is not counted as a detection.
"""
from __future__ import annotations

import cv2
import numpy as np
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
from shapely.ops import unary_union
from shapely.validation import make_valid

# Homogeneous coordinates at or below this are treated as lying on or behind the
# horizon of the document plane.
_W_EPS = 1e-9


def _as_quad(pts) -> np.ndarray | None:
    if pts is None:
        return None
    q = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if q.shape[0] != 4 or not np.all(np.isfinite(q)):
        return None
    return q


def _polygon(pts: np.ndarray):
    """Shapely geometry for a quad. Self-intersecting quads become their valid parts."""
    poly = Polygon(pts)
    if poly.is_valid:
        return poly
    fixed = make_valid(poly)
    # make_valid can return lines or points mixed in; only the area matters here.
    if isinstance(fixed, (Polygon, MultiPolygon)):
        return fixed
    if isinstance(fixed, GeometryCollection):
        parts = [g for g in fixed.geoms if isinstance(g, (Polygon, MultiPolygon))]
        if parts:
            return unary_union(parts)
    return Polygon()


def polygon_iou(a, b) -> float:
    pa, pb = _polygon(np.asarray(a, dtype=np.float64)), _polygon(np.asarray(b, dtype=np.float64))
    union = pa.union(pb).area
    if union <= 0:
        return 0.0
    return float(pa.intersection(pb).area / union)


def ji_image(pred, gt) -> float:
    """Polygon IoU in image coordinates. Not clipped to the image borders."""
    p, g = _as_quad(pred), _as_quad(gt)
    if p is None or g is None:
        return 0.0
    return polygon_iou(p, g)


def ji_docframe(pred, gt, doc_size) -> float:
    """JI as defined by the SmartDoc 2015 benchmark.

    Both quads are mapped into the document frame with the homography that sends
    the ground truth corners to the rectangle (0,0)-(w,h). The score is the IoU
    of the warped prediction with that rectangle.
    """
    p, g = _as_quad(pred), _as_quad(gt)
    if p is None or g is None:
        return 0.0
    w, h = float(doc_size[0]), float(doc_size[1])
    rect = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
    try:
        H = cv2.getPerspectiveTransform(g.astype(np.float32), rect.astype(np.float32))
    except cv2.error:
        return 0.0

    # H is only defined up to scale and OpenCV fixes h33 = 1, which can make
    # the GT corners land at negative w. Flip it so the page side is positive.
    if (np.append(g[0], 1.0) @ H[2]) < 0:
        H = -H

    ph = np.hstack([p, np.ones((4, 1))]) @ H.T
    # A corner on the far side of the document plane's horizon has no finite
    # image in the document frame; such a prediction is far off, so score it 0.
    if np.any(ph[:, 2] <= _W_EPS):
        return 0.0
    warped = ph[:, :2] / ph[:, 2:3]
    return polygon_iou(warped, rect)


def corner_error(pred, gt) -> float:
    """Mean corner distance divided by the GT diagonal (mean of both diagonals).

    The prediction is compared under all 4 cyclic shifts and the best one is
    kept, so a method that starts its corner list at another corner of the page
    is not penalized.
    """
    p, g = _as_quad(pred), _as_quad(gt)
    if p is None or g is None:
        return float("nan")
    diag = 0.5 * (np.linalg.norm(g[0] - g[2]) + np.linalg.norm(g[1] - g[3]))
    if diag <= 0:
        return float("nan")
    best = min(np.linalg.norm(np.roll(p, -k, axis=0) - g, axis=1).mean() for k in range(4))
    return float(best / diag)


def score(pred, gt, doc_size=None, doc_frame=False) -> dict:
    """All per-frame numbers for one prediction.

    With doc_frame=True and a known doc_size, JI is computed in the document
    frame (SmartDoc); otherwise in image coordinates.
    """
    ok = _as_quad(pred) is not None
    if doc_frame and doc_size is not None:
        ji = ji_docframe(pred, gt, doc_size)
    else:
        ji = ji_image(pred, gt)
    return {"ji": ji, "corner_err": corner_error(pred, gt), "ok": ok}
