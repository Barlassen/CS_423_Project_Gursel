# CS 423 Project: docloc-core

Shared code for our CS 423 term project *Where Does Geometry Break? Classical vs.
Learned Document Localization for Smartphone Scanning*.

## Overview

We compare four ways of finding the four corners of a document page in a phone
photo or video frame. Every method returns the corners, and a shared homography
step rectifies the page.

| Method | Type | Repository |
|--------|------|------------|
| M1 contour baseline: Canny, closing, largest convex contour | classical | this one |
| M2 Hough quadrilateral search | classical | CS_423_Project_Cihangir |
| M3 U-Net segmentation (MobileNetV3 encoder) | learned | CS_423_Project_Barlas |
| M4 corner heatmaps (MobileNetV3 encoder) | learned | CS_423_Project_Barlas |

All methods are evaluated on the same test sets under one protocol
([docs/protocol.md](docs/protocol.md)): SmartDoc 2015 Challenge 1, a ten-type
subset of MIDV-500, and our own campus photos.

This package holds the parts every method depends on:

- `docloc_core.api`: `Sample`, the `Method` interface and `order_corners`
- `docloc_core.data`: loaders for SmartDoc 2015 Challenge 1, MIDV-500 and our campus set
- `docloc_core.metrics`: Jaccard index (document frame and image frame) and corner error
- `docloc_core.rectify`: homography-based page rectification
- `docloc_core.evaluate`: evaluation runner and CLI
- `docloc_core.methods.m1_contour`: M1, the contour baseline
- `docloc_core.tools.label_campus`: corner labeling tool for the campus photos

The Hough method (M2) and the learned methods (M3, M4) live in separate repositories
and import this package.

## Installation

Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

The other two repositories depend on this package. When all three are cloned
side by side, install this one first with `pip install -e .` so they use the
local copy.

## Data

Datasets are not stored in the repository. Set `DOCLOC_DATA` to the data folder
(default `~/CS423/data`); the layout is described in
[docs/protocol.md](docs/protocol.md).

### Download

```bash
scripts/download_data.sh            # SmartDoc and MIDV-500
scripts/download_data.sh smartdoc   # only one of them
```

The script needs `curl`, `tar` and `unzip`, and can be run again after an
interruption; finished parts are skipped.

- **SmartDoc 2015 Challenge 1**, release v2.0.0 from
  <https://github.com/jchazalon/smartdoc15-ch1-dataset>. The script downloads
  `frames.tar.gz` and `sha256.chksum` from
  `https://github.com/jchazalon/smartdoc15-ch1-dataset/releases/download/v2.0.0/`,
  checks the SHA-256 of the archive, extracts it to `raw/smartdoc/` and deletes
  the archive.
- **MIDV-500**, from `ftp://smartengines.com/midv-500/dataset/`. We use ten of the
  50 document types, with all their clips:

  ```
  01_alb_id  06_bra_passport  11_cze_passport  16_deu_passport_new  21_esp_id_old
  26_hrv_drvlic  31_jpn_drvlic  36_pol_drvlic  41_srb_passport  46_ury_passport
  ```

  There is no checksum file, so each zip is tested with `unzip -t` and only then
  recorded as complete in `raw/indirme.log`. Each zip is about 650 MB; run
  `prepare_midv500.py` (below) to extract them and free the space.

### Preparing the data

```bash
python scripts/prepare_smartdoc.py    # writes smartdoc/index.csv, frames stay in raw/
python scripts/prepare_midv500.py     # frames to JPEG q95, writes midv500/index.csv, deletes each zip
```

Both accept `--root` to override `DOCLOC_DATA` and can be rerun safely.
`prepare_midv500.py` only touches zips that the download log marks as complete;
use `--keep-zips` to keep them.

### Campus photos

Copy the photos to `$DOCLOC_DATA/campus/images/` and label them:

```bash
python -m docloc_core.tools.label_campus
```

Click the four page corners in the order top-left, top-right, bottom-right,
bottom-left *of the page itself* (not of the image), press Enter, then type the
surface and document id in the terminal. The labels go to
`$DOCLOC_DATA/campus/labels.csv`; already labeled photos are skipped, so the tool
can be stopped and restarted. The tool opens a window, which the headless OpenCV
build used by default cannot do. For labeling, replace it with the GUI build:

```bash
pip uninstall opencv-python-headless && pip install opencv-python
```

## Running the evaluation

```bash
python -m docloc_core.evaluate \
    --method docloc_core.methods.m1_contour:ContourM1 \
    --sets smartdoc:test midv500:test campus:test \
    --out ~/CS423/results/m1_test
```

- `--method MODULE:CLASS` takes any class that follows the `Method` interface,
  for example `docloc_hough.m2:HoughM2`, `docloc_learned.m3:SegM3` or
  `docloc_learned.m4:HeatmapM4`.
- `--kwargs '{"canny_high": 120}'` passes constructor arguments (for the learned
  models: `{"weights": "/path/to/model.pt", "device": "cpu"}`).
- `--every-nth N` keeps every N-th frame, for quick checks. Final numbers use all
  frames.

The run writes `per_frame.csv` (one row per frame with JI, corner error, time and
the predicted corners) and `summary.json` (per set and per group). An empty set,
such as the campus set before the photos are labeled, is skipped with a message.
Keep scratch runs outside the repository and copy only the final small files into
`results/`.

The M1 thresholds are tuned on the SmartDoc validation split with

```bash
python scripts/tune_m1.py
```

which writes the grid and the chosen values to `results/m1_tuning/`
(`scripts/plot_m1_grid.py` draws the grid as a heatmap). Frame counts per
dataset, split and group are written to `results/data_counts.json` by
`scripts/dataset_stats.py`.

## Results so far

Data, from `results/data_counts.json`:

| Set | Split | Frames |
|---|---|---|
| SmartDoc | train (001-003) | 14,926 (3,018 with every 5th frame) |
| SmartDoc | val (004) | 4,908 |
| SmartDoc | test (005) | 5,055 |
| MIDV-500, 10 types | test | 3,000 |
| Campus | test | not collected yet |

M1 thresholds, from `results/m1_tuning/best_params.json`: grid search on every
10th SmartDoc validation frame (505 frames) selected `canny_high=30`,
`close_size=19` (validation mean JI 0.804). These are the defaults of
`ContourM1`.

M1 on the test sets, all frames, from `results/m1/summary.json` (per-frame
table in `results/m1/per_frame.csv.gz`). JI is in the document frame on
SmartDoc and in image coordinates on MIDV-500. Times are the `time_ms` of this
run (CPU, single-threaded OpenCV, Apple M2); the timing used in the report is a
separate run over 500 SmartDoc test frames (`results/cpu_timing.md` in
CS_423_Project_Barlas), where M1 takes 4.3 ms per frame on one thread.

| Set | Frames | Mean JI | JI >= 0.9 | Corner error | No detection | Median time |
|---|---|---|---|---|---|---|
| SmartDoc test | 5,055 | 0.782 | 75.0% | 0.250 | 0 | 2.9 ms |
| MIDV-500 | 3,000 | 0.242 | 0.1% | 0.453 | 834 | 4.6 ms |
| Campus | - | not run (no photos yet) | | | | |

Corner error is the mean corner distance divided by the page diagonal, over
frames with a detection.

## Corner convention

All corners are `(4, 2)` float32 arrays in input-image pixels, ordered top-left,
top-right, bottom-right, bottom-left. A method returns `None` when it finds no
document. Corners may lie outside the image.

## Report

The LaTeX sections for the data, protocol and M1 parts of the report are in
`docs/report/`, with the shared preamble and `references.bib`.
