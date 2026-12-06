"""Shared types used by every method and by the evaluation code.

Corner convention: a (4, 2) float32 array in pixel coordinates of the input
image, ordered TL, TR, BR, BL. For ground truth the order follows the document
itself (TL is the top-left of the page content), so it can differ from the
geometric order when the page is rotated in the image.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

DATASETS = ("smartdoc", "midv500", "campus")
SPLITS = ("train", "val", "test")


@dataclass
class Sample:
    sample_id: str
    dataset: str
    split: str
    image_path: str
    corners: np.ndarray
    doc_size: tuple[int, int] | None = None  # reference (width, height) of the document
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.corners = np.asarray(self.corners, dtype=np.float32).reshape(4, 2)


@runtime_checkable
class Method(Protocol):
    name: str

    def predict(self, image_bgr: np.ndarray) -> np.ndarray | None:
        """Return (4, 2) float32 corners TL, TR, BR, BL in input-image pixels.

        Corners may lie outside the image. Return None when nothing is found.
        """
        ...


def order_corners(pts) -> np.ndarray:
    """Put four points in geometric TL, TR, BR, BL order (image y axis points down)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] != 4:
        raise ValueError(f"expected 4 points, got {pts.shape[0]}")

    # Sorting by angle around the centroid gives a clockwise ring in image
    # coordinates, even for strongly rotated or non-convex inputs.
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ring = pts[np.argsort(angles)]

    # Start the ring at the point closest to the top-left (smallest x + y).
    start = int(np.argmin(ring.sum(axis=1)))
    return np.roll(ring, -start, axis=0).astype(np.float32)
