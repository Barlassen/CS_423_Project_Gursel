"""Extract MIDV-500 frames and ground truth from the downloaded zips.

A zip is processed only when the download log has a "<name>.zip OK" line, so
partially downloaded files are never touched. For each document type the
script writes midv500/<name>/<condition>/<clip>_<nn>.jpg (JPEG q95), a per-type
index midv500/<name>/index.csv, and then deletes the zip to save disk space.
It is safe to rerun: types that already have an index are skipped. The
combined midv500/index.csv is rebuilt from the per-type indexes at the end.

    python scripts/prepare_midv500.py [--root DATA_ROOT] [--keep-zips]
"""
import argparse
import csv
import json
import os
import re
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from docloc_core.data import CORNER_COLUMNS, corners_to_row, data_root

INDEX_COLUMNS = ["sample_id", "doc_type", "condition", "clip", "frame_index", "image_path",
                 "doc_w", "doc_h"] + CORNER_COLUMNS
JPEG_QUALITY = 95
FRAME_GT = re.compile(r"^(?P<doc>[^/]+)/ground_truth/(?P<cond>[A-Z]{2})/(?P<clip>[A-Z]{2}\d+)_(?P<idx>\d+)\.json$")


def completed_zips(log_path: Path) -> set[str]:
    if not log_path.exists():
        return set()
    names = set()
    for line in log_path.read_text().splitlines():
        m = re.search(r"(\S+\.zip) OK\s*$", line)
        if m:
            names.add(m.group(1))
    return names


def _decode(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("could not decode image")
    return image


def _write_csv(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def extract_zip(zip_path: Path, root: Path) -> list[dict]:
    name = zip_path.stem
    out_dir = root / "midv500" / name
    rows = []
    with zipfile.ZipFile(zip_path) as zf:
        members = set(zf.namelist())

        # The template image gives the reference document size for ji_docframe.
        doc_w = doc_h = ""
        template = f"{name}/images/{name}.tif"
        if template in members:
            h, w = _decode(zf.read(template)).shape[:2]
            doc_w, doc_h = w, h

        for member in sorted(members):
            m = FRAME_GT.match(member)
            if not m or m["doc"] != name:
                continue
            quad = json.loads(zf.read(member)).get("quad")
            image_member = f"{name}/images/{m['cond']}/{m['clip']}_{m['idx']}.tif"
            if quad is None or len(quad) != 4 or image_member not in members:
                print(f"  skipping {member}: no quad or no image")
                continue

            image = _decode(zf.read(image_member))
            rel = f"midv500/{name}/{m['cond']}/{m['clip']}_{m['idx']}.jpg"
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                raise RuntimeError(f"JPEG encoding failed for {image_member}")
            (root / rel).write_bytes(buf.tobytes())

            rows.append({
                "sample_id": f"{name}_{m['clip']}_{m['idx']}",
                "doc_type": name,
                "condition": m["cond"],
                "clip": m["clip"],
                "frame_index": int(m["idx"]),
                "image_path": rel,
                "doc_w": doc_w,
                "doc_h": doc_h,
                **corners_to_row(quad),
            })

    if not rows:
        raise RuntimeError(f"no annotated frames found in {zip_path}")
    _write_csv(out_dir / "index.csv", rows)
    return rows


def rebuild_index(root: Path) -> list[dict]:
    rows = []
    for part in sorted((root / "midv500").glob("*/index.csv")):
        with open(part, newline="") as f:
            rows.extend(csv.DictReader(f))
    rows.sort(key=lambda r: r["sample_id"])
    _write_csv(root / "midv500" / "index.csv", rows)
    return rows


def prepare(root: Path, keep_zips: bool = False) -> list[dict]:
    zip_dir = root / "raw" / "midv500_zips"
    done = completed_zips(root / "raw" / "indirme.log")
    for zip_path in sorted(zip_dir.glob("*.zip")):
        name = zip_path.stem
        if zip_path.name not in done:
            print(f"{name}: download not finished, skipped")
            continue
        if (root / "midv500" / name / "index.csv").exists():
            print(f"{name}: already extracted")
        else:
            rows = extract_zip(zip_path, root)
            print(f"{name}: {len(rows)} frames")
        if not keep_zips:
            zip_path.unlink()
            print(f"{name}: zip removed")
    (root / "midv500").mkdir(parents=True, exist_ok=True)
    return rebuild_index(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default=None, help="data root (default: $DOCLOC_DATA or ~/CS423/data)")
    parser.add_argument("--keep-zips", action="store_true", help="do not delete zips after extraction")
    args = parser.parse_args()

    root = data_root(args.root)
    rows = prepare(root, keep_zips=args.keep_zips)
    print(f"midv500/index.csv: {len(rows)} frames")
    print("per document type:", dict(sorted(Counter(r["doc_type"] for r in rows).items())))
    print("per condition:", dict(sorted(Counter(r["condition"] for r in rows).items())))


if __name__ == "__main__":
    main()
