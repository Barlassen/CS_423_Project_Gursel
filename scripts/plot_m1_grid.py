"""Heatmap of the M1 validation grid (mean JI per threshold pair).

    python scripts/plot_m1_grid.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=Path, default=REPO / "results" / "m1_tuning" / "grid.csv")
    ap.add_argument("--out", type=Path, default=REPO / "docs" / "report" / "figures" / "m1_grid.png")
    args = ap.parse_args(argv)

    grid = pd.read_csv(args.grid)
    table = grid.pivot(index="canny_high", columns="close_size", values="mean_ji").sort_index()
    best = grid.sort_values(["mean_ji", "frac_ji_ge_0.9"], ascending=False).iloc[0]

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    im = ax.imshow(table.values, cmap="viridis", vmin=0, vmax=1, aspect="auto", origin="lower")
    ax.set_xticks(range(len(table.columns)), [f"{c:g}" for c in table.columns])
    ax.set_yticks(range(len(table.index)), [f"{c:g}" for c in table.index])
    ax.set_xlabel("closing kernel size $k$")
    ax.set_ylabel("Canny upper threshold $t_c$")
    for i, ch in enumerate(table.index):
        for j, k in enumerate(table.columns):
            v = table.loc[ch, k]
            bold = ch == best["canny_high"] and k == best["close_size"]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5,
                    color="black" if v > 0.6 else "white", fontweight="bold" if bold else "normal")
    fig.colorbar(im, ax=ax, label="mean JI (val)")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
