"""Grid search for the two M1 thresholds on the SmartDoc validation split.

    python scripts/tune_m1.py --every-nth 10

For every (canny_high, close_size) pair the evaluator writes its per-frame
table to OUT/runs/<config>/. The grid with one row per pair goes to
OUT/grid.csv and the chosen pair to OUT/best_params.json; both small files
are also copied to results/m1_tuning/ in this repository.

Selection: highest mean JI, ties broken by the share of frames with
JI >= 0.9. Only the validation split is used here.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from docloc_core.data import load
from docloc_core.evaluate import run
from docloc_core.methods.m1_contour import ContourM1

REPO = Path(__file__).resolve().parents[1]
CANNY_HIGH = [20, 30, 40, 50, 75, 100, 150, 200, 250]
CLOSE_SIZE = [1, 3, 5, 7, 9, 11, 15, 19, 25]


def config_name(canny_high, close_size) -> str:
    return f"ch{canny_high:g}_k{close_size}"


def frame_stats(df: pd.DataFrame) -> dict:
    return {
        "n": len(df),
        "mean_ji": float(df["ji"].mean()),
        "frac_ji_ge_0.9": float((df["ji"] >= 0.9).mean()),
        "mean_corner_err": float(df["corner_err"].mean()),
        "failures": int((~df["ok"].astype(bool)).sum()),
        "median_time_ms": float(df["time_ms"].median()),
    }


def tune(samples, canny_values, close_values, out_dir, reader=None, resume=False) -> pd.DataFrame:
    out_dir = Path(out_dir)
    rows = []
    for ch in canny_values:
        for k in close_values:
            run_dir = out_dir / "runs" / config_name(ch, k)
            csv = run_dir / "per_frame.csv"
            if not (resume and csv.exists()):
                run(ContourM1(canny_high=ch, close_size=k), samples, run_dir, reader=reader, progress=False)
            df = pd.read_csv(csv)
            row = {"canny_high": ch, "close_size": k, **frame_stats(df)}
            rows.append(row)
            print(f"{config_name(ch, k):>12}  mean JI {row['mean_ji']:.4f}  "
                  f"JI>=0.9 {row['frac_ji_ge_0.9']:.3f}  failures {row['failures']}", flush=True)

    grid = pd.DataFrame(rows)
    grid.to_csv(out_dir / "grid.csv", index=False, float_format="%.6g")
    return grid


def pick_best(grid: pd.DataFrame) -> dict:
    best = grid.sort_values(["mean_ji", "frac_ji_ge_0.9"], ascending=False).iloc[0]
    return {
        "canny_high": float(best["canny_high"]),
        "close_size": int(best["close_size"]),
        "mean_ji": float(best["mean_ji"]),
        "frac_ji_ge_0.9": float(best["frac_ji_ge_0.9"]),
        "mean_corner_err": float(best["mean_corner_err"]),
        "n": int(best["n"]),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--every-nth", type=int, default=10)
    ap.add_argument("--canny-high", type=float, nargs="+", default=CANNY_HIGH)
    ap.add_argument("--close-size", type=int, nargs="+", default=CLOSE_SIZE)
    ap.add_argument("--out", type=Path, default=Path("~/CS423/results/tune_m1").expanduser())
    ap.add_argument("--save", type=Path, default=REPO / "results" / "m1_tuning",
                    help="where to copy grid.csv and best_params.json")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--resume", action="store_true", help="reuse finished configurations in --out")
    args = ap.parse_args(argv)

    samples = load("smartdoc", split="val", every_nth=args.every_nth, root=args.data_root)
    if not samples:
        raise SystemExit("No SmartDoc validation frames found. Run scripts/prepare_smartdoc.py first.")
    print(f"{len(samples)} validation frames, {len(args.canny_high) * len(args.close_size)} configurations")

    args.out.mkdir(parents=True, exist_ok=True)
    grid = tune(samples, args.canny_high, args.close_size, args.out, resume=args.resume)

    best = pick_best(grid)
    best.update({"split": "smartdoc:val", "every_nth": args.every_nth, "criterion": "mean_ji"})
    with open(args.out / "best_params.json", "w") as f:
        json.dump(best, f, indent=2)
    print("best:", json.dumps(best))

    args.save.mkdir(parents=True, exist_ok=True)
    for name in ("grid.csv", "best_params.json"):
        shutil.copy(args.out / name, args.save / name)


if __name__ == "__main__":
    main()
