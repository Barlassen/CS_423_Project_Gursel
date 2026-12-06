import json
import math

import cv2
import numpy as np
import pandas as pd
import pytest

from docloc_core import evaluate
from docloc_core.api import Sample
from docloc_core.evaluate import COLUMNS, run
from docloc_core.metrics import ji_docframe

GT = np.array([[10, 10], [50, 12], [52, 70], [8, 68]], dtype=np.float32)


class LookupMethod:
    """Returns a stored prediction based on the gray level of the image."""

    name = "lookup"

    def __init__(self, preds=None):
        self.preds = preds or {}

    def predict(self, image_bgr):
        key = int(image_bgr[0, 0, 0])
        value = self.preds.get(key)
        if isinstance(value, str):
            raise RuntimeError("broken frame")
        return value


class PerfectMethod:
    name = "perfect"

    def __init__(self, shift=0.0):
        self.shift = shift

    def predict(self, image_bgr):
        return GT + self.shift


def make_sample(tmp_path, idx, dataset, meta, corners=GT, doc_size=None):
    path = tmp_path / f"img_{idx:03d}.png"
    cv2.imwrite(str(path), np.full((80, 64, 3), idx, dtype=np.uint8))
    split = "val" if dataset == "smartdoc" else "test"
    return Sample(f"{dataset}_{idx}", dataset, split, str(path), corners, doc_size, meta)


def read_png(sample):
    return cv2.imread(sample.image_path, cv2.IMREAD_COLOR)


@pytest.fixture
def samples(tmp_path):
    out = []
    for i, bg in enumerate(["background01", "background01", "background02"]):
        out.append(make_sample(tmp_path, i, "smartdoc",
                               {"background": bg, "doc_type": "letter"}, doc_size=(210, 297)))
    for i, cond in zip(range(3, 6), ["TS", "TS", "KA"]):
        out.append(make_sample(tmp_path, i, "midv500", {"condition": cond, "doc_type": "alb_id"}))
    return out


def test_run_writes_csv_and_summary(tmp_path, samples):
    shifted = GT + np.array([3, 0], dtype=np.float32)
    preds = {0: GT, 1: shifted, 2: None, 3: GT, 4: "raise", 5: shifted}
    out = tmp_path / "out"
    df, summary = run(LookupMethod(preds), samples, out, reader=read_png, progress=False)

    csv = pd.read_csv(out / "per_frame.csv")
    assert list(csv.columns) == COLUMNS
    assert len(csv) == 6
    on_disk = json.loads((out / "summary.json").read_text())
    assert on_disk == json.loads(json.dumps(summary))

    by_id = csv.set_index("sample_id")
    assert by_id.loc["smartdoc_0", "ji"] == pytest.approx(1.0)
    assert by_id.loc["smartdoc_0", "corner_err"] == pytest.approx(0.0, abs=1e-6)
    # SmartDoc JI is measured in the document frame.
    expected = ji_docframe(shifted, GT, (210, 297))
    assert by_id.loc["smartdoc_1", "ji"] == pytest.approx(expected, rel=1e-4)

    # None prediction and an exception are both missed detections.
    for sid in ["smartdoc_2", "midv500_4"]:
        assert by_id.loc[sid, "ji"] == 0
        assert not by_id.loc[sid, "ok"]
        assert math.isnan(by_id.loc[sid, "corner_err"])
        assert math.isnan(by_id.loc[sid, "px0"])
    assert by_id.loc["smartdoc_0", "px1"] == pytest.approx(50)
    assert (csv["time_ms"] >= 0).all()
    assert summary["errors"] == 1

    sd = summary["sets"]["smartdoc:val"]
    assert sd["n"] == 3
    assert sd["failures"] == 1
    assert sd["mean_ji"] == pytest.approx((1 + expected + 0) / 3, rel=1e-4)
    assert sd["frac_ji_ge_0.9"] == pytest.approx((1 + (expected >= 0.9)) / 3)
    for key in ["mean_corner_err", "median_time_ms", "mean_time_ms"]:
        assert key in sd
    assert set(sd["groups"]) == {"background"}
    assert sd["groups"]["background"]["background01"]["n"] == 2
    assert sd["groups"]["background"]["background02"]["failures"] == 1
    assert sd["groups"]["background"]["background02"]["mean_corner_err"] is None

    mv = summary["sets"]["midv500:test"]
    assert mv["n"] == 3 and mv["failures"] == 1
    assert set(mv["groups"]) == {"condition"}
    assert mv["groups"]["condition"]["TS"]["n"] == 2


def test_run_campus_groups_by_surface(tmp_path):
    samples = [make_sample(tmp_path, i, "campus", {"surface": s, "doc_id": "c1"})
               for i, s in enumerate(["desk", "desk", "floor"])]
    _, summary = run(PerfectMethod(), samples, tmp_path / "out", reader=read_png, progress=False)
    entry = summary["sets"]["campus:test"]
    assert entry["mean_ji"] == pytest.approx(1.0)
    assert entry["groups"]["surface"]["floor"]["n"] == 1


def test_run_empty_sample_list(tmp_path):
    df, summary = run(PerfectMethod(), [], tmp_path / "out", reader=read_png, progress=False)
    assert len(df) == 0
    assert summary["sets"] == {}
    assert list(pd.read_csv(tmp_path / "out" / "per_frame.csv").columns) == COLUMNS


def test_opencv_threads_restored(tmp_path, samples):
    before = cv2.getNumThreads()
    seen = []

    class Probe(PerfectMethod):
        def predict(self, image_bgr):
            seen.append(cv2.getNumThreads())
            return super().predict(image_bgr)

    run(Probe(), samples, tmp_path / "out", reader=read_png, progress=False)
    assert set(seen) == {1}
    assert cv2.getNumThreads() == before


def test_cli_skips_empty_set(tmp_path, samples, monkeypatch, capsys):
    sets = {
        ("smartdoc", "val"): [s for s in samples if s.dataset == "smartdoc"],
        ("midv500", "test"): [s for s in samples if s.dataset == "midv500"],
        ("campus", "test"): [],
    }
    calls = []

    def fake_load(dataset, split, every_nth, root):
        calls.append((dataset, split, every_nth))
        return sets[(dataset, split)]

    monkeypatch.setattr(evaluate, "_load_set", fake_load)
    monkeypatch.setattr(evaluate, "_default_reader", read_png)
    out = tmp_path / "cli"
    code = evaluate.main([
        "--method", "test_evaluate:PerfectMethod", "--kwargs", '{"shift": 1.0}',
        "--sets", "smartdoc:val", "midv500:test", "campus:test",
        "--every-nth", "5", "--out", str(out), "--no-progress",
    ])
    assert code == 0
    assert calls == [("smartdoc", "val", 5), ("midv500", "test", 5), ("campus", "test", 5)]
    printed = capsys.readouterr().out
    assert "Skipping campus:test" in printed

    summary = json.loads((out / "summary.json").read_text())
    assert summary["method"] == "perfect"
    assert summary["kwargs"] == {"shift": 1.0}
    assert summary["skipped"] == {"campus:test": "empty"}
    assert set(summary["sets"]) == {"smartdoc:val", "midv500:test"}
    assert len(pd.read_csv(out / "per_frame.csv")) == 6


def test_cli_only_empty_sets(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "_load_set", lambda *a: [])
    code = evaluate.main(["--method", "test_evaluate:PerfectMethod", "--sets", "campus:test",
                          "--out", str(tmp_path / "o"), "--no-progress"])
    assert code == 0
    summary = json.loads((tmp_path / "o" / "summary.json").read_text())
    assert summary["sets"] == {}


def test_load_method_rejects_bad_spec():
    with pytest.raises(ValueError):
        evaluate.load_method("docloc_core.metrics")
