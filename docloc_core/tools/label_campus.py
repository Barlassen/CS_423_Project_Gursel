"""Click the four page corners of each campus photo and append them to labels.csv.

    python -m docloc_core.tools.label_campus [--root DATA_ROOT]

Click the corners in the order TL, TR, BR, BL as seen on the page itself (TL is
the top-left of the text, not of the image). Keys:

    u / backspace   undo the last point
    r               clear all points
    enter / n       accept (needs 4 points); surface and doc id are asked in the terminal
    s               skip this photo for now
    q / esc         quit

Only photos that are not yet in labels.csv are shown, so the tool can be
stopped and restarted at any time.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from docloc_core.data import CAMPUS_COLUMNS, CAMPUS_EXTENSIONS, corners_to_row, data_root

WINDOW = "label_campus"
MAX_SIDE = 1100
CORNER_NAMES = ["TL", "TR", "BR", "BL"]


def labeled_filenames(labels_csv: Path) -> set[str]:
    if not labels_csv.exists():
        return set()
    with open(labels_csv, newline="") as f:
        return {row["filename"] for row in csv.DictReader(f)}


def pending_images(images_dir: Path, labels_csv: Path) -> list[Path]:
    if not images_dir.exists():
        return []
    done = labeled_filenames(labels_csv)
    return sorted(p for p in images_dir.iterdir()
                  if p.suffix.lower() in CAMPUS_EXTENSIONS and p.name not in done)


def append_label(labels_csv: Path, filename: str, surface: str, doc_id: str, corners) -> None:
    corners = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    new_file = not labels_csv.exists() or labels_csv.stat().st_size == 0
    labels_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(labels_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CAMPUS_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow({"filename": filename, "surface": surface, "doc_id": doc_id,
                         **corners_to_row(corners)})


def display_scale(shape, max_side: int = MAX_SIDE) -> float:
    return min(1.0, max_side / max(shape[:2]))


def to_image_coords(points, scale: float) -> np.ndarray:
    return np.asarray(points, dtype=np.float64).reshape(-1, 2) / scale


def known_values(labels_csv: Path, column: str) -> list[str]:
    if not labels_csv.exists():
        return []
    with open(labels_csv, newline="") as f:
        return sorted({row[column] for row in csv.DictReader(f) if row[column]})


def _ask(prompt: str, default: str) -> str:
    answer = input(f"{prompt} [{default}]: ").strip() if default else input(f"{prompt}: ").strip()
    return answer or default


def _draw(view, points):
    canvas = view.copy()
    for i, (x, y) in enumerate(points):
        p = (int(round(x)), int(round(y)))
        cv2.circle(canvas, p, 6, (0, 0, 255), 2)
        cv2.putText(canvas, CORNER_NAMES[i], (p[0] + 8, p[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if i > 0:
            q = tuple(int(round(v)) for v in points[i - 1])
            cv2.line(canvas, q, p, (0, 255, 0), 2)
    if len(points) == 4:
        cv2.line(canvas, tuple(int(round(v)) for v in points[3]),
                 tuple(int(round(v)) for v in points[0]), (0, 255, 0), 2)
    hint = f"next: {CORNER_NAMES[len(points)]}" if len(points) < 4 else "enter = save"
    cv2.putText(canvas, hint, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    return canvas


def label_image(path: Path):
    """Show one photo and collect four clicks. Returns corners, 'skip' or 'quit'."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)  # same reader as docloc_core.data
    if image is None:
        print(f"cannot read {path.name}, skipped")
        return "skip"
    scale = display_scale(image.shape)
    view = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    points = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv2.setMouseCallback(WINDOW, on_mouse)
    while True:
        cv2.imshow(WINDOW, _draw(view, points))
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("u"), 8, 127) and points:
            points.pop()
        elif key == ord("r"):
            points.clear()
        elif key in (13, 10, ord("n")) and len(points) == 4:
            return to_image_coords(points, scale)
        elif key == ord("s"):
            return "skip"
        elif key in (ord("q"), 27):
            return "quit"


def main():
    parser = argparse.ArgumentParser(description="Label page corners of the campus photos.")
    parser.add_argument("--root", default=None, help="data root (default: $DOCLOC_DATA or ~/CS423/data)")
    args = parser.parse_args()

    campus = data_root(args.root) / "campus"
    labels_csv = campus / "labels.csv"
    todo = pending_images(campus / "images", labels_csv)
    if not todo:
        print(f"nothing to label in {campus / 'images'}")
        return

    surfaces = known_values(labels_csv, "surface")
    if surfaces:
        print("surfaces used so far:", ", ".join(surfaces))
    surface, doc_id = "", ""

    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    except cv2.error:
        raise SystemExit("this OpenCV build has no GUI support (opencv-python-headless); "
                         "install opencv-python to use the labeling tool")
    for i, path in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {path.name}")
        result = label_image(path)
        if isinstance(result, str):
            if result == "quit":
                break
            continue
        surface = _ask("surface", surface)
        doc_id = _ask("doc id", doc_id)
        append_label(labels_csv, path.name, surface, doc_id, result)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
