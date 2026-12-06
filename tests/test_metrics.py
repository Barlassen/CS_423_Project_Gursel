import math

import cv2
import numpy as np
import pytest

from docloc_core.metrics import corner_error, ji_docframe, ji_image, polygon_iou, score
from docloc_core.rectify import estimate_aspect_ratio, warp_document

SQUARE = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float32)


def quad(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)


def apply_h(H, pts):
    pts = np.asarray(pts, dtype=np.float64)
    ph = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    return (ph[:, :2] / ph[:, 2:3]).astype(np.float32)


# A fixed homography that tilts the page like a hand-held phone photo.
H_CAM = np.array([[0.30, 0.04, 400.0], [-0.03, 0.28, 250.0], [1.2e-4, 8.0e-5, 1.0]])
DOC = (2100, 2970)


def test_identical_quads():
    assert ji_image(SQUARE, SQUARE) == pytest.approx(1.0)
    assert ji_docframe(SQUARE, SQUARE, (10, 10)) == pytest.approx(1.0)
    assert corner_error(SQUARE, SQUARE) == pytest.approx(0.0)


def test_partial_overlap():
    # Overlap 5x10 = 50, union 150.
    assert ji_image(quad(5, 0, 15, 10), SQUARE) == pytest.approx(1 / 3)
    # Pred inside GT: 25 / 100.
    assert ji_image(quad(0, 0, 5, 5), SQUARE) == pytest.approx(0.25)
    assert ji_image(quad(20, 20, 30, 30), SQUARE) == 0.0


def test_orientation_does_not_matter():
    assert ji_image(quad(5, 0, 15, 10)[::-1], SQUARE) == pytest.approx(1 / 3)
    assert ji_image(np.roll(SQUARE, 2, axis=0), SQUARE) == pytest.approx(1.0)


def test_corner_error_value():
    # Shift by (3, 4): every corner is 5 px off, diagonal is 10*sqrt(2).
    pred = SQUARE + np.array([3, 4], dtype=np.float32)
    assert corner_error(pred, SQUARE) == pytest.approx(5 / (10 * math.sqrt(2)))


@pytest.mark.parametrize("k", [1, 2, 3])
def test_corner_error_rotated_order(k):
    gt = np.array([[12, 30], [210, 22], [220, 300], [5, 280]], dtype=np.float32)
    pred = gt + np.array([[2, -1], [3, 4], [-5, 2], [1, 1]], dtype=np.float32)
    base = corner_error(pred, gt)
    assert base > 0
    assert corner_error(np.roll(pred, k, axis=0), gt) == pytest.approx(base)


def test_quads_outside_image():
    # Image is 100x100, GT covers it, prediction extends past the top-left border.
    # IoU is not clipped to the image: 2500 / (10000 + 10000 - 2500).
    gt = quad(0, 0, 100, 100)
    pred = quad(-50, -50, 50, 50)
    assert ji_image(pred, gt) == pytest.approx(2500 / 17500)
    far = quad(-1000, -900, -800, -700)
    assert ji_image(far, gt) == 0.0
    assert np.isfinite(corner_error(far, gt))


def test_none_prediction():
    assert ji_image(None, SQUARE) == 0.0
    assert ji_docframe(None, SQUARE, (10, 10)) == 0.0
    assert math.isnan(corner_error(None, SQUARE))
    s = score(None, SQUARE, (10, 10), doc_frame=True)
    assert s["ji"] == 0.0 and math.isnan(s["corner_err"]) and s["ok"] is False


def test_nan_prediction_counts_as_missing():
    bad = SQUARE.copy()
    bad[1, 0] = np.nan
    s = score(bad, SQUARE)
    assert s["ji"] == 0.0 and s["ok"] is False


def test_self_intersecting_prediction():
    bowtie = np.array([[0, 0], [10, 10], [10, 0], [0, 10]], dtype=np.float32)
    value = ji_image(bowtie, SQUARE)
    assert 0.0 <= value <= 1.0
    # The two triangles of the bowtie cover half the square.
    assert value == pytest.approx(0.5)
    assert 0.0 <= ji_docframe(bowtie, SQUARE, (10, 10)) <= 1.0


def test_degenerate_quads():
    line = np.array([[0, 0], [10, 0], [20, 0], [30, 0]], dtype=np.float32)
    assert ji_image(line, SQUARE) == 0.0
    assert polygon_iou(line, line) == 0.0
    assert ji_docframe(SQUARE, line, (10, 10)) == 0.0


def test_docframe_on_synthetic_homography():
    w, h = DOC
    rect = quad(0, 0, w, h)
    gt = apply_h(H_CAM, rect)
    # Prediction = left half of the page in document coordinates.
    pred = apply_h(H_CAM, quad(0, 0, w / 2, h))
    assert ji_docframe(pred, gt, DOC) == pytest.approx(0.5, abs=1e-4)
    # In the image the two halves have different areas because of perspective,
    # so image-frame JI is not 0.5.
    assert abs(ji_image(pred, gt) - 0.5) > 0.01
    assert ji_docframe(gt, gt, DOC) == pytest.approx(1.0, abs=1e-6)

    # Prediction overhanging the page by 10% on the right: 1 / 1.1.
    pred = apply_h(H_CAM, quad(0, 0, 1.1 * w, h))
    assert ji_docframe(pred, gt, DOC) == pytest.approx(1 / 1.1, abs=1e-4)


def test_docframe_when_horizon_crosses_image():
    # Strong tilt: the image origin lies beyond the horizon of the page plane,
    # so the normalized homography has negative w on the page itself.
    to_doc = np.array([[1, 0, -200], [0, 1, -200], [0.004, 0.004, -1.0]])
    H = np.linalg.inv(to_doc)
    w, h = 100, 140
    gt = apply_h(H, quad(0, 0, w, h))
    assert ji_docframe(gt, gt, (w, h)) == pytest.approx(1.0, abs=1e-5)
    assert ji_docframe(apply_h(H, quad(0, 0, w / 2, h)), gt, (w, h)) == pytest.approx(0.5, abs=1e-4)


def test_docframe_independent_of_doc_size_scale():
    w, h = DOC
    gt = apply_h(H_CAM, quad(0, 0, w, h))
    pred = gt + np.array([[5, 3], [-4, 6], [2, -7], [8, 1]], dtype=np.float32)
    a = ji_docframe(pred, gt, (w, h))
    b = ji_docframe(pred, gt, (w / 10, h / 10))
    assert a == pytest.approx(b, abs=1e-6)


def test_docframe_corner_past_horizon_scores_zero():
    gt = apply_h(H_CAM, quad(0, 0, *DOC))
    # Image points x with l . (x, 1) = 0 map to infinity in the document frame.
    # Mirror the GT corner TL across that line to get a point behind it.
    l = np.linalg.inv(H_CAM)[2]
    side = np.dot(l, np.append(gt[0], 1))
    behind = gt[0] - 2 * side * l[:2] / np.dot(l[:2], l[:2])
    assert np.dot(l, np.append(behind, 1)) * side < 0
    pred = gt.copy()
    pred[2] = behind
    assert ji_docframe(pred, gt, DOC) == 0.0


# Rectification


def project_page(w, h, rvec, t, f, size):
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
    pts = np.array([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0]], dtype=np.float64)
    pts -= [w / 2, h / 2, 0]
    K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1]])
    x = (K @ (pts @ R.T + t).T).T
    return (x[:, :2] / x[:, 2:]).astype(np.float32)


@pytest.mark.parametrize("w,h,rvec,f", [
    (210, 297, (0.4, 0.2, 0.1), 1500),
    (297, 210, (-0.5, 0.3, 0.8), 1000),
    (85.6, 54, (0.2, -0.6, -0.3), 1200),
])
def test_aspect_ratio_from_perspective(w, h, rvec, f):
    size = (1920, 1080)
    c = project_page(w, h, rvec, [5, -3, 450], f, size)
    assert estimate_aspect_ratio(c, size) == pytest.approx(w / h, rel=1e-3)


def test_aspect_ratio_fronto_parallel_falls_back():
    c = quad(100, 50, 400, 250)
    assert estimate_aspect_ratio(c, (640, 480)) == pytest.approx(1.5)


def test_warp_document_shape_and_content():
    size = (1280, 720)
    c = project_page(210, 297, (0.3, -0.2, 0.05), [0, 0, 500], 1100, size)
    image = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    cv2.fillConvexPoly(image, np.round(c).astype(np.int32), (255, 255, 255))
    page = warp_document(image, c, long_side=600)
    assert page.shape[0] == 600
    assert page.shape[1] == pytest.approx(600 * 210 / 297, abs=1)
    # The page fills the output, apart from a thin rim from rounding.
    assert page[5:-5, 5:-5].mean() > 250
