"""Dataset loaders.

Every dataset is described by a CSV index under the data root (see
docs/protocol.md). Image paths in the index files are relative to the root,
so the same index works on any machine once DOCLOC_DATA points to the data.

    smartdoc/index.csv   built by scripts/prepare_smartdoc.py
    midv500/index.csv    built by scripts/prepare_midv500.py
    campus/labels.csv    written by docloc_core.tools.label_campus
"""
from __future__ import annotations

import csv
import os
import warnings
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .api import DATASETS, SPLITS, Sample

DEFAULT_ROOT = os.path.expanduser("~/CS423/data")

# SmartDoc is split by document model so that no page is seen in training and test.
SMARTDOC_SPLITS = {"001": "train", "002": "train", "003": "train", "004": "val", "005": "test"}

CORNER_COLUMNS = ["tl_x", "tl_y", "tr_x", "tr_y", "br_x", "br_y", "bl_x", "bl_y"]
CAMPUS_COLUMNS = ["filename", "surface", "doc_id"] + CORNER_COLUMNS
CAMPUS_EXTENSIONS = (".jpg", ".jpeg", ".png")


def data_root(root=None) -> Path:
    return Path(root or os.environ.get("DOCLOC_DATA") or DEFAULT_ROOT)


def corners_from_row(row) -> np.ndarray:
    return np.array([float(row[c]) for c in CORNER_COLUMNS], dtype=np.float32).reshape(4, 2)


def corners_to_row(corners) -> dict:
    flat = np.asarray(corners, dtype=np.float64).reshape(-1)
    return {c: f"{v:.3f}" for c, v in zip(CORNER_COLUMNS, flat)}


def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _require(path: Path, script: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run {script} first (data root: {path.parent.parent})")


def _load_smartdoc(root: Path) -> list[Sample]:
    index = root / "smartdoc" / "index.csv"
    _require(index, "scripts/prepare_smartdoc.py")
    samples = []
    for row in _read_csv(index):
        samples.append(Sample(
            sample_id=row["sample_id"],
            dataset="smartdoc",
            split=SMARTDOC_SPLITS[row["doc_id"]],
            image_path=str(root / row["image_path"]),
            corners=corners_from_row(row),
            doc_size=(int(float(row["doc_w"])), int(float(row["doc_h"]))),
            meta={
                "background": row["background"],
                "doc_type": row["doc_type"],
                "doc_id": row["doc_id"],
                "video": row["video"],
                "frame_index": int(row["frame_index"]),
            },
        ))
    return samples


def _load_midv500(root: Path) -> list[Sample]:
    index = root / "midv500" / "index.csv"
    _require(index, "scripts/prepare_midv500.py")
    samples = []
    for row in _read_csv(index):
        doc_size = None
        if row.get("doc_w") and row.get("doc_h"):
            doc_size = (int(row["doc_w"]), int(row["doc_h"]))
        samples.append(Sample(
            sample_id=row["sample_id"],
            dataset="midv500",
            split="test",
            image_path=str(root / row["image_path"]),
            corners=corners_from_row(row),
            doc_size=doc_size,
            meta={
                "doc_type": row["doc_type"],
                "condition": row["condition"],
                "clip": row["clip"],
                "frame_index": int(row["frame_index"]),
            },
        ))
    return samples


def _load_campus(root: Path) -> list[Sample]:
    labels = root / "campus" / "labels.csv"
    if not labels.exists():
        return []
    samples = []
    for row in _read_csv(labels):
        path = root / "campus" / "images" / row["filename"]
        if not path.exists():
            warnings.warn(f"campus label without image: {row['filename']}")
            continue
        samples.append(Sample(
            sample_id="campus_" + Path(row["filename"]).stem,
            dataset="campus",
            split="test",
            image_path=str(path),
            corners=corners_from_row(row),
            doc_size=None,
            meta={"surface": row["surface"], "doc_id": row["doc_id"]},
        ))
    return samples


_LOADERS = {"smartdoc": _load_smartdoc, "midv500": _load_midv500, "campus": _load_campus}


def _sequence_key(s: Sample):
    if s.dataset == "smartdoc":
        return s.meta["video"]
    if s.dataset == "midv500":
        return (s.meta["doc_type"], s.meta["clip"])
    return None  # campus photos are independent


def subsample(samples: list[Sample], every_nth: int) -> list[Sample]:
    """Keep every n-th frame of each video clip, starting with the first frame."""
    if every_nth <= 1:
        return list(samples)
    groups = defaultdict(list)
    for s in samples:
        groups[_sequence_key(s)].append(s)
    kept = []
    for group in groups.values():
        group.sort(key=lambda s: (s.meta.get("frame_index", 0), s.sample_id))
        kept.extend(group[::every_nth])
    kept.sort(key=lambda s: s.sample_id)
    return kept


def load(dataset: str, split: str | None = None, every_nth: int = 1, root=None) -> list[Sample]:
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}, expected one of {DATASETS}")
    if split is not None and split not in SPLITS:
        raise ValueError(f"unknown split {split!r}, expected one of {SPLITS}")
    if every_nth < 1:
        raise ValueError("every_nth must be >= 1")

    samples = _LOADERS[dataset](data_root(root))
    if split is not None:
        samples = [s for s in samples if s.split == split]
    samples.sort(key=lambda s: s.sample_id)
    return subsample(samples, every_nth)


def read_image(sample: Sample) -> np.ndarray:
    # cv2.imread applies the EXIF orientation, which matters for the campus phone
    # photos. The labeling tool reads images the same way, so labels match.
    image = cv2.imread(sample.image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot read image {sample.image_path}")
    return image
