"""Count frames per dataset, split and group and write them to results/data_counts.json.

    python scripts/dataset_stats.py
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from docloc_core.data import load

REPO = Path(__file__).resolve().parents[1]
GROUP_KEY = {"smartdoc": "background", "midv500": "condition", "campus": "surface"}


def counts(samples, key) -> dict:
    return dict(sorted(Counter(s.meta.get(key, "") for s in samples).items()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", type=Path, default=REPO / "results" / "data_counts.json")
    args = ap.parse_args(argv)

    out = {}
    for dataset, key in GROUP_KEY.items():
        try:
            samples = load(dataset, root=args.data_root)
        except FileNotFoundError as e:
            out[dataset] = {"missing": str(e)}
            continue
        entry = {"total": len(samples)}
        for split in ("train", "val", "test"):
            part = [s for s in samples if s.split == split]
            if not part:
                continue
            entry[split] = {
                "frames": len(part),
                "every_5th": len(load(dataset, split=split, every_nth=5, root=args.data_root)),
                key: counts(part, key),
            }
            if dataset == "smartdoc":
                entry[split]["videos"] = len({s.meta["video"] for s in part})
                entry[split]["doc_ids"] = sorted({s.meta["doc_id"] for s in part})
            if dataset == "midv500":
                entry[split]["doc_types"] = counts(part, "doc_type")
                entry[split]["clips"] = len({(s.meta["doc_type"], s.meta["clip"]) for s in part})
        out[dataset] = entry

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
