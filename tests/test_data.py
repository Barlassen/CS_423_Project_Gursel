import csv
import gzip
import importlib.util
import json
import os
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from docloc_core import data
from docloc_core.api import Sample
from docloc_core.tools import label_campus

REPO = Path(__file__).resolve().parents[1]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare_smartdoc = _load_script("prepare_smartdoc")
prepare_midv500 = _load_script("prepare_midv500")


def _write_image(path, h=60, w=80, value=128):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((h, w, 3), value, np.uint8))


def _fake_smartdoc(root, frames_per_video=6):
    raw = root / "raw" / "smartdoc"
    header = ["bg_name", "bg_id", "model_name", "model_id", "modeltype_name", "modeltype_id",
              "model_subid", "image_path", "frame_index", "model_width", "model_height",
              "tl_x", "tl_y", "bl_x", "bl_y", "br_x", "br_y", "tr_x", "tr_y"]
    rows = []
    for bg in ("background01", "background02"):
        for doc_id in ("001", "002", "003", "004", "005"):
            model = f"letter{doc_id}"
            for frame in range(1, frames_per_video + 1):
                rel = f"{bg}/{model}/frame_{frame:04d}.jpeg"
                _write_image(raw / rel)
                # metadata order is TL, BL, BR, TR
                rows.append([bg, 0, model, 0, "letter", 1, int(doc_id) - 1, rel, frame,
                             "2100.0", "2970.0", 10, 5, 12, 50, 70, 52, 68, 4])
    raw.mkdir(parents=True, exist_ok=True)
    with gzip.open(raw / "metadata.csv.gz", "wt", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    return len(rows)


def test_smartdoc_convert_row_reorders_corners():
    meta = {"bg_name": "background03", "model_name": "tax004", "modeltype_name": "tax",
            "image_path": "background03/tax004/frame_0012.jpeg", "frame_index": "12",
            "model_width": "2100.0", "model_height": "2970.0",
            "tl_x": "1", "tl_y": "2", "bl_x": "3", "bl_y": "4",
            "br_x": "5", "br_y": "6", "tr_x": "7", "tr_y": "8"}
    row = prepare_smartdoc.convert_row(meta)
    assert row["sample_id"] == "background03_tax004_0012"
    assert row["split"] == "val"
    assert row["doc_id"] == "004"
    assert row["image_path"] == "raw/smartdoc/background03/tax004/frame_0012.jpeg"
    np.testing.assert_allclose(data.corners_from_row(row), [[1, 2], [7, 8], [5, 6], [3, 4]])


def test_smartdoc_index_and_loader(tmp_path):
    n = _fake_smartdoc(tmp_path)
    rows = prepare_smartdoc.build_index(tmp_path)
    assert len(rows) == n

    everything = data.load("smartdoc", root=tmp_path)
    assert len(everything) == n
    by_split = {s: data.load("smartdoc", split=s, root=tmp_path) for s in ("train", "val", "test")}
    assert [len(by_split[s]) for s in ("train", "val", "test")] == [36, 12, 12]
    assert {x.meta["doc_id"] for x in by_split["train"]} == {"001", "002", "003"}
    assert {x.meta["doc_id"] for x in by_split["val"]} == {"004"}
    assert {x.meta["doc_id"] for x in by_split["test"]} == {"005"}

    s = by_split["test"][0]
    assert isinstance(s, Sample)
    assert s.dataset == "smartdoc" and s.doc_size == (2100, 2970)
    assert s.corners.shape == (4, 2) and s.corners.dtype == np.float32
    np.testing.assert_allclose(s.corners, [[10, 5], [68, 4], [70, 52], [12, 50]])
    assert set(s.meta) == {"background", "doc_type", "doc_id", "video", "frame_index"}

    image = data.read_image(s)
    assert image.dtype == np.uint8 and image.shape == (60, 80, 3)


def test_every_nth_is_per_video(tmp_path):
    _fake_smartdoc(tmp_path, frames_per_video=7)
    prepare_smartdoc.build_index(tmp_path)
    test = data.load("smartdoc", split="test", every_nth=3, root=tmp_path)
    # 2 videos, frames 1, 4, 7 of each
    assert len(test) == 6
    assert sorted({s.meta["frame_index"] for s in test}) == [1, 4, 7]


def test_load_rejects_bad_arguments(tmp_path):
    with pytest.raises(ValueError):
        data.load("nope", root=tmp_path)
    with pytest.raises(ValueError):
        data.load("campus", split="dev", root=tmp_path)
    with pytest.raises(ValueError):
        data.load("campus", every_nth=0, root=tmp_path)
    with pytest.raises(FileNotFoundError):
        data.load("smartdoc", root=tmp_path)


def test_data_root_uses_env(monkeypatch, tmp_path):
    monkeypatch.setenv("DOCLOC_DATA", str(tmp_path))
    assert data.data_root() == tmp_path
    monkeypatch.delenv("DOCLOC_DATA")
    assert data.data_root() == Path(os.path.expanduser("~/CS423/data"))


def _tif_bytes(h, w, value=100):
    ok, buf = cv2.imencode(".tif", np.full((h, w, 3), value, np.uint8))
    assert ok
    return buf.tobytes()


def _fake_midv_zip(zip_dir, name, clips=("TS01", "PA01"), frames=3):
    zip_dir.mkdir(parents=True, exist_ok=True)
    path = zip_dir / f"{name}.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{name}/images/{name}.tif", _tif_bytes(40, 64))
        zf.writestr(f"{name}/ground_truth/{name}.json", json.dumps({"field01": {"quad": [[0, 0]] * 4}}))
        for clip in clips:
            cond = clip[:2]
            for i in range(1, frames + 1):
                quad = [[-5, 10], [90, 12], [88, 150], [2, 148]]
                zf.writestr(f"{name}/ground_truth/{cond}/{clip}_{i:02d}.json", json.dumps({"quad": quad}))
                zf.writestr(f"{name}/images/{cond}/{clip}_{i:02d}.tif", _tif_bytes(160, 90))
        zf.writestr(f"{name}/videos/{clips[0]}.mp4", b"not a video")
    return path


def test_completed_zips_reads_only_ok_lines(tmp_path):
    log = tmp_path / "indirme.log"
    log.write_text("[14:49] SmartDoc basliyor\nframes.tar.gz: OK\n[14:51] 01_alb_id.zip OK\n"
                   "[14:52] 06_bra_passport.zip FAILED\n")
    assert prepare_midv500.completed_zips(log) == {"01_alb_id.zip"}
    assert prepare_midv500.completed_zips(tmp_path / "missing.log") == set()


def test_prepare_midv500(tmp_path):
    zip_dir = tmp_path / "raw" / "midv500_zips"
    done_zip = _fake_midv_zip(zip_dir, "01_alb_id")
    partial_zip = _fake_midv_zip(zip_dir, "06_bra_passport")
    (tmp_path / "raw" / "indirme.log").write_text("[10:00] 01_alb_id.zip OK\n")

    rows = prepare_midv500.prepare(tmp_path)
    assert len(rows) == 6
    assert not done_zip.exists()
    assert partial_zip.exists()  # not marked OK in the log yet

    samples = data.load("midv500", root=tmp_path)
    assert len(samples) == 6
    assert all(s.split == "test" for s in samples)
    assert data.load("midv500", split="train", root=tmp_path) == []
    s = samples[0]
    assert s.sample_id == "01_alb_id_PA01_01"
    assert s.doc_size == (64, 40)
    assert s.meta == {"doc_type": "01_alb_id", "condition": "PA", "clip": "PA01", "frame_index": 1}
    np.testing.assert_allclose(s.corners, [[-5, 10], [90, 12], [88, 150], [2, 148]])
    assert s.image_path.endswith(".jpg")
    assert data.read_image(s).shape == (160, 90, 3)
    assert len(data.load("midv500", every_nth=2, root=tmp_path)) == 4

    # second document finishes later; rerun only adds it
    with open(tmp_path / "raw" / "indirme.log", "a") as f:
        f.write("[10:05] 06_bra_passport.zip OK\n")
    rows = prepare_midv500.prepare(tmp_path)
    assert len(rows) == 12
    assert not partial_zip.exists()
    assert sorted({r["doc_type"] for r in rows}) == ["01_alb_id", "06_bra_passport"]

    # rerunning with nothing new keeps the index unchanged
    assert len(prepare_midv500.prepare(tmp_path)) == 12


def test_campus_empty(tmp_path):
    assert data.load("campus", root=tmp_path) == []
    (tmp_path / "campus" / "images").mkdir(parents=True)
    assert data.load("campus", split="test", root=tmp_path) == []
    # header only
    with open(tmp_path / "campus" / "labels.csv", "w", newline="") as f:
        csv.writer(f).writerow(data.CAMPUS_COLUMNS)
    assert data.load("campus", root=tmp_path) == []


def test_campus_labels_roundtrip(tmp_path):
    images = tmp_path / "campus" / "images"
    labels = tmp_path / "campus" / "labels.csv"
    for name in ("b.jpg", "a.jpg", "c.png"):
        _write_image(images / name, h=100, w=120)
    (images / "notes.txt").write_text("ignore me")

    assert [p.name for p in label_campus.pending_images(images, labels)] == ["a.jpg", "b.jpg", "c.png"]
    label_campus.append_label(labels, "a.jpg", "wood desk", "lecture_notes", [[1, 2], [100, 3], [99, 90], [2, 88]])
    label_campus.append_label(labels, "c.png", "carpet", "receipt", [[5, 5], [60, 5], [60, 70], [5, 70]])
    assert [p.name for p in label_campus.pending_images(images, labels)] == ["b.jpg"]
    assert label_campus.known_values(labels, "surface") == ["carpet", "wood desk"]

    samples = data.load("campus", root=tmp_path)
    assert [s.sample_id for s in samples] == ["campus_a", "campus_c"]
    s = samples[0]
    assert s.split == "test" and s.doc_size is None
    assert s.meta == {"surface": "wood desk", "doc_id": "lecture_notes"}
    np.testing.assert_allclose(s.corners, [[1, 2], [100, 3], [99, 90], [2, 88]])
    assert data.read_image(s).shape == (100, 120, 3)


def test_campus_missing_image_is_skipped(tmp_path):
    labels = tmp_path / "campus" / "labels.csv"
    label_campus.append_label(labels, "gone.jpg", "desk", "x", np.zeros((4, 2)))
    with pytest.warns(UserWarning):
        assert data.load("campus", root=tmp_path) == []


def test_display_scale_and_coords():
    scale = label_campus.display_scale((4000, 3000, 3), max_side=1000)
    assert scale == pytest.approx(0.25)
    assert label_campus.display_scale((500, 400, 3), max_side=1000) == 1.0
    np.testing.assert_allclose(label_campus.to_image_coords([(10, 20), (30, 40)], scale),
                               [[40, 80], [120, 160]])


REAL_ROOT = data.data_root()


@pytest.mark.skipif(not (REAL_ROOT / "smartdoc" / "index.csv").exists(), reason="SmartDoc index not built")
def test_real_smartdoc():
    train = data.load("smartdoc", split="train")
    val = data.load("smartdoc", split="val")
    test = data.load("smartdoc", split="test")
    assert {s.meta["doc_id"] for s in train} == {"001", "002", "003"}
    assert {s.meta["doc_id"] for s in val} == {"004"}
    assert {s.meta["doc_id"] for s in test} == {"005"}
    for split in (train, val, test):
        assert {s.meta["background"] for s in split} == {f"background0{i}" for i in range(1, 6)}
    s = test[0]
    image = data.read_image(s)
    h, w = image.shape[:2]
    # ground truth must fall inside the frame for SmartDoc
    assert (s.corners[:, 0] >= 0).all() and (s.corners[:, 0] < w).all()
    assert (s.corners[:, 1] >= 0).all() and (s.corners[:, 1] < h).all()
    every5 = data.load("smartdoc", split="train", every_nth=5)
    assert len(train) / 5 <= len(every5) <= len(train) / 5 + 45  # at most one extra per video


@pytest.mark.skipif(not (REAL_ROOT / "midv500" / "index.csv").exists(), reason="MIDV-500 index not built")
def test_real_midv500():
    samples = data.load("midv500")
    assert samples
    assert {s.meta["condition"] for s in samples} <= set("TS TA KS KA HS HA PS PA CS CA".split())
    s = samples[0]
    assert s.doc_size is not None
    assert data.read_image(s).ndim == 3
