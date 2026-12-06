"""Evaluation runner shared by all methods.

Python:
    from docloc_core.evaluate import run
    run(method, samples, "results/m1_test")

Command line:
    python -m docloc_core.evaluate --method docloc_core.methods.m1_contour:ContourM1 \
        --sets smartdoc:test midv500:test campus:test --out results/m1_test

Writes per_frame.csv (one row per frame) and summary.json (per set and per
group: background for SmartDoc, condition for MIDV-500, surface for campus).
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from .api import Sample
from .metrics import score

COLUMNS = [
    "sample_id", "dataset", "split", "background", "doc_type", "condition", "surface",
    "ji", "corner_err", "time_ms", "ok",
    "px0", "py0", "px1", "py1", "px2", "py2", "px3", "py3",
]
GROUP_KEYS = ("background", "condition", "surface")


def _default_reader(sample: Sample) -> np.ndarray:
    from .data import read_image

    return read_image(sample)


def _set_name(dataset: str, split: str) -> str:
    return f"{dataset}:{split}"


def _float_or_none(x) -> float | None:
    x = float(x)
    return None if math.isnan(x) else x


def _stats(df: pd.DataFrame) -> dict:
    n = len(df)
    if n == 0:
        return {"n": 0, "mean_ji": None, "frac_ji_ge_0.9": None, "mean_corner_err": None,
                "median_time_ms": None, "mean_time_ms": None, "failures": 0}
    # Corner error is only defined for frames with a detection.
    return {
        "n": n,
        "mean_ji": float(df["ji"].mean()),
        "frac_ji_ge_0.9": float((df["ji"] >= 0.9).mean()),
        "mean_corner_err": _float_or_none(df["corner_err"].mean()),
        "median_time_ms": float(df["time_ms"].median()),
        "mean_time_ms": float(df["time_ms"].mean()),
        "failures": int((~df["ok"].astype(bool)).sum()),
    }


def summarize(df: pd.DataFrame) -> dict:
    sets = {}
    for (dataset, split), part in df.groupby(["dataset", "split"], sort=False):
        entry = _stats(part)
        groups = {}
        for key in GROUP_KEYS:
            values = part[key].fillna("").astype(str)
            if (values == "").all():
                continue
            groups[key] = {str(v): _stats(g) for v, g in part.groupby(values, sort=True) if v != ""}
        entry["groups"] = groups
        sets[_set_name(dataset, split)] = entry
    return sets


def _predict(method, image):
    """Call predict() and time it. Errors count as missed detections."""
    t0 = time.perf_counter()
    try:
        pred = method.predict(image)
        err = None
    except Exception:
        pred, err = None, traceback.format_exc()
    elapsed = (time.perf_counter() - t0) * 1000.0
    return pred, elapsed, err


def run(method, samples: list[Sample], out_dir, reader=None, progress: bool = True,
        extra_summary: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Run `method` on `samples`, write per_frame.csv and summary.json to `out_dir`.

    `reader` maps a Sample to a BGR image (default: docloc_core.data.read_image).
    Returns the per-frame table and the summary dict.
    """
    reader = reader or _default_reader
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    errors = 0
    old_threads = cv2.getNumThreads()
    # Single-threaded OpenCV so CPU times are comparable across methods. Some
    # builds (the GCD backend on macOS) ignore 1 and only go sequential with 0.
    cv2.setNumThreads(1)
    if cv2.getNumThreads() != 1:
        cv2.setNumThreads(0)
    try:
        if samples:
            # One untimed call so lazy initialization does not land on the first frame.
            _predict(method, reader(samples[0]))

        for s in tqdm(samples, desc=getattr(method, "name", "method"), disable=not progress or not samples):
            image = reader(s)
            pred, elapsed, err = _predict(method, image)
            if err is not None:
                if errors == 0:
                    print(f"predict() raised on {s.sample_id}:\n{err}", file=sys.stderr)
                errors += 1

            m = score(pred, s.corners, s.doc_size, doc_frame=(s.dataset == "smartdoc"))
            row = {
                "sample_id": s.sample_id,
                "dataset": s.dataset,
                "split": s.split,
                "background": s.meta.get("background", ""),
                "doc_type": s.meta.get("doc_type", ""),
                "condition": s.meta.get("condition", ""),
                "surface": s.meta.get("surface", ""),
                "ji": m["ji"],
                "corner_err": m["corner_err"],
                "time_ms": elapsed,
                "ok": m["ok"],
            }
            p = np.asarray(pred, dtype=np.float64).reshape(4, 2) if m["ok"] else np.full((4, 2), np.nan)
            for i in range(4):
                row[f"px{i}"], row[f"py{i}"] = p[i, 0], p[i, 1]
            rows.append(row)
    finally:
        cv2.setNumThreads(old_threads)

    df = pd.DataFrame(rows, columns=COLUMNS)
    df.to_csv(out_dir / "per_frame.csv", index=False, float_format="%.6g")

    summary = {"method": getattr(method, "name", type(method).__name__)}
    if extra_summary:
        summary.update(extra_summary)
    summary["errors"] = errors
    summary["sets"] = summarize(df)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return df, summary


def load_method(spec: str, kwargs: dict | None = None):
    module_name, _, class_name = spec.partition(":")
    if not class_name:
        raise ValueError(f"--method must look like MODULE:CLASS, got {spec!r}")
    cls = getattr(importlib.import_module(module_name), class_name)
    return cls(**(kwargs or {}))


def _load_set(dataset: str, split: str | None, every_nth: int, root) -> list[Sample]:
    from .data import load

    return load(dataset, split=split, every_nth=every_nth, root=root)


def _parse_set(spec: str) -> tuple[str, str | None]:
    dataset, _, split = spec.partition(":")
    return dataset, (split or None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate a document localization method.")
    ap.add_argument("--method", required=True, help="MODULE:CLASS")
    ap.add_argument("--kwargs", default="{}", help="JSON dict passed to the constructor")
    ap.add_argument("--sets", nargs="+", required=True, help="dataset:split, e.g. smartdoc:test")
    ap.add_argument("--every-nth", type=int, default=1, help="keep every n-th frame")
    ap.add_argument("--root", default=None, help="data root (default: $DOCLOC_DATA)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--no-progress", action="store_true")
    args = ap.parse_args(argv)

    kwargs = json.loads(args.kwargs)
    method = load_method(args.method, kwargs)

    samples, evaluated, skipped = [], [], {}
    for spec in args.sets:
        dataset, split = _parse_set(spec)
        try:
            part = _load_set(dataset, split, args.every_nth, args.root)
        except FileNotFoundError as e:
            print(f"Skipping {spec}: data not found ({e})")
            skipped[spec] = f"data not found: {e}"
            continue
        if not part:
            print(f"Skipping {spec}: no samples (set is empty)")
            skipped[spec] = "empty"
            continue
        print(f"{spec}: {len(part)} frames")
        samples.extend(part)
        evaluated.append(spec)

    extra = {
        "method_spec": args.method,
        "kwargs": kwargs,
        "requested_sets": args.sets,
        "every_nth": args.every_nth,
        "skipped": skipped,
    }
    _, summary = run(method, samples, args.out, progress=not args.no_progress, extra_summary=extra)

    for name, s in summary["sets"].items():
        print(f"{name}: n={s['n']} mean JI={s['mean_ji']:.4f} JI>=0.9={s['frac_ji_ge_0.9']:.3f} "
              f"median time={s['median_time_ms']:.1f} ms failures={s['failures']}")
    if not evaluated:
        print("No set had any samples; nothing was evaluated.")
    print(f"Wrote {Path(args.out) / 'per_frame.csv'} and {Path(args.out) / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
