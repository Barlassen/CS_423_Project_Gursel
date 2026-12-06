"""Build smartdoc/index.csv from the SmartDoc 2015 Challenge 1 release (v2.0.0).

The frames are not copied; the index points to raw/smartdoc/<background>/<model>/.
metadata.csv.gz lists the corners as TL, BL, BR, TR, they are written here in
our TL, TR, BR, BL order.

    python scripts/prepare_smartdoc.py [--root DATA_ROOT]
"""
import argparse
import csv
import gzip
import os
from collections import Counter
from pathlib import Path

from docloc_core.data import CORNER_COLUMNS, SMARTDOC_SPLITS, data_root

INDEX_COLUMNS = ["sample_id", "split", "background", "doc_type", "doc_id", "video",
                 "frame_index", "image_path", "doc_w", "doc_h"] + CORNER_COLUMNS


def convert_row(meta: dict, raw_rel: str = "raw/smartdoc") -> dict:
    background = meta["bg_name"]
    model = meta["model_name"]
    doc_id = model[-3:]  # letter003 -> 003
    frame = int(meta["frame_index"])
    row = {
        "sample_id": f"{background}_{model}_{frame:04d}",
        "split": SMARTDOC_SPLITS[doc_id],
        "background": background,
        "doc_type": meta["modeltype_name"],
        "doc_id": doc_id,
        "video": f"{background}_{model}",
        "frame_index": frame,
        "image_path": f"{raw_rel}/{meta['image_path']}",
        "doc_w": int(float(meta["model_width"])),
        "doc_h": int(float(meta["model_height"])),
    }
    for corner in ("tl", "tr", "br", "bl"):
        row[f"{corner}_x"] = meta[f"{corner}_x"]
        row[f"{corner}_y"] = meta[f"{corner}_y"]
    return row


def build_index(root: Path) -> list[dict]:
    raw = root / "raw" / "smartdoc"
    with gzip.open(raw / "metadata.csv.gz", "rt", newline="") as f:
        rows = [convert_row(m) for m in csv.DictReader(f)]

    missing = [r["image_path"] for r in rows if not (root / r["image_path"]).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} frames listed in metadata are missing, e.g. {missing[0]}")

    rows.sort(key=lambda r: r["sample_id"])
    out = root / "smartdoc" / "index.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, out)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default=None, help="data root (default: $DOCLOC_DATA or ~/CS423/data)")
    args = parser.parse_args()

    root = data_root(args.root)
    rows = build_index(root)
    print(f"wrote {root / 'smartdoc' / 'index.csv'} with {len(rows)} frames")
    print("per split:", dict(sorted(Counter(r["split"] for r in rows).items())))
    print("per background:", dict(sorted(Counter(r["background"] for r in rows).items())))
    print("videos:", len({r["video"] for r in rows}))


if __name__ == "__main__":
    main()
