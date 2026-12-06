# Evaluation protocol

This is the protocol every method in the project is evaluated with. The report
section `docs/report/protocol.tex` describes the same rules in paper form. If
something here changes, change both.

## Data folder

Data lives outside the repositories, in `$DOCLOC_DATA` (default `~/CS423/data`):

```
raw/
  smartdoc/            SmartDoc Ch1 v2.0.0 frames and metadata.csv.gz
  midv500_zips/        MIDV-500 zips (deleted after extraction)
  indirme.log          download log, one "<name>.zip OK" line per verified zip
smartdoc/index.csv     frame index (frames stay in raw/smartdoc)
midv500/               frames as JPEG q95, per-type and combined index.csv
campus/                images/ + labels.csv
cache/                 384 px training caches
```

`scripts/download_data.sh` fills `raw/`; `scripts/prepare_smartdoc.py`,
`scripts/prepare_midv500.py` and the campus labeling tool write the rest.

## Datasets and splits

### SmartDoc 2015 Challenge 1 (train, val, test)

Release v2.0.0 (frames + `metadata.csv.gz`). 6 document types, 5 pages per
type, 5 backgrounds, 150 clips, 24,889 annotated frames.

Split by page number, the same for every type and every background:

| Split | Pages | Clips | Use |
|-------|-------|-------|-----|
| train | 001, 002, 003 | 90 | training the learned models |
| val   | 004 | 30 | checkpoint selection, tuning classical thresholds |
| test  | 005 | 30 | final evaluation only |

- No page is in two splits. Backgrounds and types are shared, so SmartDoc tests
  generalization to new pages, not to new scenes.
- Training uses every 5th frame of each clip (`every_nth=5`), because
  neighbouring frames are almost identical.
- The final test evaluation uses every frame of the test split.
- Ground truth in `metadata.csv.gz` is ordered TL, BL, BR, TR; the loader
  converts it to TL, TR, BR, BL. `doc_size` is the reference page size
  (`model_width`, `model_height`) = 2100 x 2970.

### MIDV-500 (test only)

10 of the 50 document types, all 10 clips per type (5 conditions x 2 phones):

| Code | Condition |
|------|-----------|
| TS, TA | document on a table |
| KS, KA | document on a keyboard |
| HS, HA | document held in hand |
| PS, PA | document partly outside the frame |
| CS, CA | cluttered background |

The second letter identifies the phone. Types used (also listed in
`scripts/download_data.sh`): `01_alb_id`, `06_bra_passport`, `11_cze_passport`,
`16_deu_passport_new`, `21_esp_id_old`, `26_hrv_drvlic`, `31_jpn_drvlic`,
`36_pol_drvlic`, `41_srb_passport`, `46_ury_passport`.

Frames are converted from TIFF to JPEG quality 95 during preparation. All
methods see the same converted frames. In PS/PA clips some ground-truth corners
lie outside the image.

### Campus set (test only)

About 150 phone photos of printed pages on different surfaces, labeled with
`docloc_core.tools.label_campus`. Stored as `campus/images/` and
`campus/labels.csv` under the data root. Until the photos are collected the set is empty
and the evaluation skips it with a message.

## Tuning rules

- Classical methods (M1, M2): grid search over the two main thresholds on the
  SmartDoc **validation** split, objective = mean JI (document frame). The full
  grid is kept as the sensitivity result. Tuning runs may subsample the
  validation frames to save time (`scripts/tune_m1.py` uses every 10th by
  default); the setting used is written next to the result.
- Learned methods (M3, M4): trained on the train split, checkpoint chosen on the
  validation split. Input size 384 px. Three seeds per model.
- The test splits are run once with fixed settings. MIDV-500 and campus are never
  used for training, tuning or checkpoint selection.

## Method interface

A method gets the full-resolution BGR image and returns a `(4, 2)` float32 array
of corners in input-image pixels, ordered TL, TR, BR, BL (geometric order, see
`docloc_core.api.order_corners`), or `None` when it finds no document. Corners
may lie outside the image. Any resizing happens inside `predict()`.

## Metrics

Notation: `G` = ground-truth quadrilateral (document order), `P` = predicted
quadrilateral, `|.|` = polygon area.

### Jaccard index, document frame (SmartDoc)

Follows the SmartDoc benchmark. With reference page size `w x h`, let `H` be the
homography that maps the four GT corners to `(0,0), (w,0), (w,h), (0,h)`, and
`R` that rectangle. Then

    JI_doc = |H(P) ∩ R| / |H(P) ∪ R|

`H(P)` is the polygon through the four transformed predicted corners. Every part
of the page gets the same weight, independent of its distance to the camera.

### Jaccard index, image frame (MIDV-500, campus)

    JI_img = |P ∩ G| / |P ∪ G|

computed in image pixels. Polygons are **not** clipped to the image: when part of
the document is outside the frame, the GT still describes the whole document and a
method only gets full credit if it places the hidden corners correctly.

For both versions, invalid (self-intersecting) predicted polygons are repaired
before computing areas, so a badly ordered prediction gets a low score rather
than an error.

### Corner error (all sets)

    CE = min over k in {0,1,2,3} of  (1 / 4d) * sum_i || p[(i+k) mod 4] - g[i] ||

`d` is the mean length of the two GT diagonals. The minimum over the four cyclic
shifts removes the dependence on which corner is listed first (methods return
geometric order, GT follows the document). Computed in image pixels.

### Missing detections

`None` gives JI = 0, CE = NaN and `ok = False`. Mean corner error is averaged
over frames with a detection; the number of missing detections is reported next
to it.

### Reported per set and per group

- `n`, mean JI, share of frames with JI >= 0.9, mean corner error, median and
  mean time per frame, number of frames without a detection (`failures` in
  `summary.json`).
- Groups: SmartDoc background and document type, MIDV-500 condition, campus
  surface.
- For the failure analysis, a frame counts as a failure if JI < 0.9 or there
  is no detection.
- Learned methods: mean ± std over the 3 seeds. Classical methods: sensitivity to
  their two thresholds on validation.

## Timing

- CPU only, Apple M2, 16 GB RAM, for every method (including the learned ones,
  which are trained on MPS). No other heavy job runs during a timing run.
- The timer wraps `predict()` only. Image decoding and metric computation are
  excluded; resizing and post-processing inside the method are included.
- Timing is a separate run (`scripts/cpu_timing.py` in CS_423_Project_Barlas),
  not the `time_ms` column of the accuracy runs: every method processes the same
  500 evenly spaced SmartDoc test frames after 10 warm-up frames, once with one
  thread for PyTorch and OpenCV and once with the library defaults.
- The headline number is the median time per frame with one thread.
- Model size: number of parameters and size of the weight file for M3 and M4.

## Outputs

`python -m docloc_core.evaluate` writes, per run:

- `per_frame.csv`: `sample_id, dataset, split, background, doc_type, condition,
  surface, ji, corner_err, time_ms, ok, px0, py0, px1, py1, px2, py2, px3, py3`.
  The `ji` column is `JI_doc` on SmartDoc and `JI_img` elsewhere.
- `summary.json`: the numbers above, per set and per group.

Scratch runs go to `~/CS423/results/<run>/`. Only the final small files
(CSV, JSON, PNG) are copied into `results/` of the repository that owns the
method. Every number in the README or the report must come from one of these
files.
