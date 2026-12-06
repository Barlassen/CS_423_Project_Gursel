# CS 423 Project: docloc-core

Shared code for our CS 423 term project *Where Does Geometry Break? Classical vs.
Learned Document Localization for Smartphone Scanning*.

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

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Datasets are not stored in the repository. Set `DOCLOC_DATA` to the data folder
(default `~/CS423/data`). See `docs/protocol.md` for the folder layout and the
evaluation protocol.

## Corner convention

All corners are `(4, 2)` float32 arrays in input-image pixels, ordered top-left,
top-right, bottom-right, bottom-left. A method returns `None` when it finds no
document.
