import cv2
import numpy as np
import pytest

from docloc_core.api import Method
from docloc_core.methods.m1_contour import ContourM1


def textured_background(h, w, seed=0):
    rng = np.random.default_rng(seed)
    coarse = cv2.resize(rng.uniform(70, 140, (h // 40, w // 40)), (w, h), interpolation=cv2.INTER_CUBIC)
    fine = cv2.GaussianBlur(rng.normal(0, 25, (h, w)), (0, 0), 1.0)
    gray = np.clip(coarse + fine, 0, 255)
    # Short dark strokes, roughly like wood grain or scattered clutter.
    for _ in range(80):
        x, y = rng.integers(0, w), rng.integers(0, h)
        dx, dy = rng.integers(-60, 61), rng.integers(-8, 9)
        cv2.line(gray, (int(x), int(y)), (int(x + dx), int(y + dy)), float(rng.uniform(20, 60)), 2)
    tint = np.array([0.8, 0.95, 1.1])  # slightly warm, like a wooden desk
    return np.clip(gray[..., None] * tint, 0, 255).astype(np.uint8)


def page_image(corners, h=720, w=960, seed=0):
    img = textured_background(h, w, seed)
    cv2.fillPoly(img, [np.round(corners).astype(np.int32)], (235, 238, 240))
    # A few dark "text lines" inside the page; they must not affect the outline.
    tl, tr, br, bl = corners
    for t in np.linspace(0.15, 0.85, 8):
        a = tl + t * (bl - tl) + 0.1 * (tr - tl)
        b = tr + t * (br - tr) - 0.1 * (tr - tl)
        cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), (40, 40, 40), 2)
    return img


def corner_dist(pred, gt):
    # Best over the four cyclic shifts, so the test does not depend on
    # which corner the method calls "top-left".
    return min(np.linalg.norm(np.roll(pred, k, axis=0) - gt, axis=1).max() for k in range(4))


PAGE = np.array([[260, 110], [700, 140], [740, 640], [210, 600]], dtype=np.float32)

# The synthetic background is much busier than the SmartDoc scenes the defaults
# were tuned on, so the geometry tests fix thresholds that suit these images.
SYNTH = {"canny_high": 100, "close_size": 5}


def test_implements_method_protocol():
    m = ContourM1()
    assert isinstance(m, Method)
    assert m.name


def test_finds_page_on_textured_background():
    pred = ContourM1(**SYNTH).predict(page_image(PAGE))
    assert pred is not None
    assert pred.shape == (4, 2) and pred.dtype == np.float32
    assert corner_dist(pred, PAGE) < 6


def test_output_is_in_input_coordinates():
    # 1920 px wide input is processed at 640 px; corners must be scaled back.
    big = PAGE * 2
    img = page_image(big, h=1440, w=1920, seed=1)
    pred = ContourM1(working_size=640, **SYNTH).predict(img)
    assert pred is not None
    assert corner_dist(pred, big) < 12


def test_rotated_page_order():
    a = np.deg2rad(35)
    base = np.array([[-180, -240], [180, -240], [180, 240], [-180, 240]], dtype=np.float32)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float32)
    corners = base @ rot.T + np.array([480, 360], dtype=np.float32)
    pred = ContourM1(**SYNTH).predict(page_image(corners, seed=2))
    assert pred is not None
    assert corner_dist(pred, corners) < 6
    # Geometric order: clockwise in image coordinates, TL has the smallest x + y.
    x, y = pred[:, 0], pred[:, 1]
    assert 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0
    assert np.argmin(pred.sum(axis=1)) == 0


def test_grayscale_input():
    gray = cv2.cvtColor(page_image(PAGE), cv2.COLOR_BGR2GRAY)
    pred = ContourM1(**SYNTH).predict(gray)
    assert pred is not None
    assert corner_dist(pred, PAGE) < 6


def test_page_cut_by_image_border():
    # Bottom of the page is outside the frame, so the border is an open chain.
    gt = PAGE + np.array([0, 200], dtype=np.float32)
    pred = ContourM1(**SYNTH).predict(page_image(gt))
    assert pred is not None
    np.testing.assert_allclose(pred[:2], gt[:2], atol=6)
    assert np.all(pred[2:, 1] >= 700)


def test_blank_image_returns_none():
    img = np.full((480, 640, 3), 128, dtype=np.uint8)
    assert ContourM1(**SYNTH).predict(img) is None


@pytest.mark.parametrize("canny_high,close_size", [(50, 1), (100, 5), (200, 9)])
def test_thresholds_are_configurable(canny_high, close_size):
    m = ContourM1(canny_high=canny_high, close_size=close_size)
    assert m.canny_high == canny_high and m.close_size == close_size
    pred = m.predict(page_image(PAGE))
    assert pred is not None
    assert corner_dist(pred, PAGE) < 8
