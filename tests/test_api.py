import numpy as np
import pytest

from docloc_core.api import Method, Sample, order_corners

TL, TR, BR, BL = (10, 20), (110, 25), (105, 220), (5, 210)
EXPECTED = np.array([TL, TR, BR, BL], dtype=np.float32)


@pytest.mark.parametrize("perm", [(0, 1, 2, 3), (2, 0, 3, 1), (3, 2, 1, 0), (1, 3, 0, 2)])
def test_order_corners_any_permutation(perm):
    pts = EXPECTED[list(perm)]
    out = order_corners(pts)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, EXPECTED)


def test_order_corners_rotated_square():
    # Square rotated by 30 degrees around (100, 100).
    a = np.deg2rad(30)
    base = np.array([[-50, -50], [50, -50], [50, 50], [-50, 50]], dtype=np.float32)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts = base @ rot.T + 100
    out = order_corners(pts[::-1])
    # Result must be clockwise in image coordinates (positive shoelace sum).
    x, y = out[:, 0], out[:, 1]
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    assert area > 0
    assert np.argmin(out.sum(axis=1)) == 0


def test_order_corners_rejects_wrong_count():
    with pytest.raises(ValueError):
        order_corners(np.zeros((3, 2)))


def test_sample_casts_corners():
    s = Sample("x", "smartdoc", "test", "/tmp/x.jpg", [[0, 0], [1, 0], [1, 1], [0, 1]])
    assert s.corners.dtype == np.float32
    assert s.corners.shape == (4, 2)
    assert s.doc_size is None
    assert s.meta == {}


def test_method_protocol():
    class Dummy:
        name = "dummy"

        def predict(self, image_bgr):
            return None

    assert isinstance(Dummy(), Method)
