# %%
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path.cwd()
if ROOT.name == "src":
    ROOT = ROOT.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

def read_yolo_polygons(label_path, width, height):
    """One polygon per line of the file: 'class x1 y1 x2 y2 ...' (normalised 0-1)."""
    polygons = []
    for line in Path(label_path).read_text().split("\n"):
        values = line.split()
        if len(values) < 7: # class + at least 3 points
            continue
        xy = np.array(values[1:], dtype=float).reshape(-1, 2)
        xy = xy * [width, height] # normalised -> pixels
        polygons.append(xy.round().astype(np.int32))
    return polygons

# %%
def show_labels(image_path, label_path, out_name):
    img = cv2.imread(str(image_path))
    h, w = img.shape[:2]
    polygons = read_yolo_polygons(label_path, w, h)

    overlay = img.copy()
    for poly in polygons:
        cv2.fillPoly(overlay, [poly], (0, 200, 255)) # filled, orange
    vis = cv2.addWeighted(overlay, 0.35, img, 0.65, 0) # semi-transparent
    cv2.polylines(vis, polygons, True, (0, 0, 255), 4) # red outline

    plt.figure(figsize=(8, 12))
    plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    plt.title(f"{Path(image_path).name}: {len(polygons)} text lines")
    plt.axis("off")
    plt.savefig(RESULTS / out_name, dpi=120, bbox_inches="tight")
    plt.show()

name = "002_541_001"
show_labels(DATA / "bentham_train" / f"{name}.jpg",
            ROOT / "annotations/batch-01" / f"{name}.txt",
            f"pilot_{name}.png")

# %%
# Pilot check: my CVAT export drawn on the training page
name = "002_541_001"
show_labels(DATA / "bentham_train" / f"{name}.jpg",
            DATA / "cvat_export/pilot/labels/train" / f"{name}.txt",
            f"pilot_{name}.png")

# %% Cell: all 20 annotated pages, one colour per class -> results/annotations/<batch>/<page>.jpg
COLOURS = {0: (40, 40, 220),   # text-line: red (OpenCV uses BGR)
           1: (220, 110, 20),  # marginal_note: blue
           2: (20, 150, 20)}   # stamp: green
NAMES = {0: "text-line", 1: "marginal_note", 2: "stamp"}
MAX_SIDE = 1600   # smaller copies: readable, and small enough for GitHub

def read_polygons_with_class(label_path, width, height):
    """[(class_id, polygon in pixels)] from a YOLO label file."""
    result = []
    for line in Path(label_path).read_text().split("\n"):
        values = line.split()
        if len(values) < 7:
            continue
        xy = np.array(values[1:], dtype=float).reshape(-1, 2) * [width, height]
        result.append((int(values[0]), xy.round().astype(np.int32)))
    return result

for batch in ["batch-01", "batch-02"]:
    out_dir = RESULTS / "annotations" / batch
    out_dir.mkdir(parents=True, exist_ok=True)
    for label_path in sorted((ROOT / "annotations" / batch).glob("*.txt")):
        img = cv2.imread(str(DATA / "bentham_train" / f"{label_path.stem}.jpg"))
        h, w = img.shape[:2]
        polygons = read_polygons_with_class(label_path, w, h)

        overlay = img.copy()
        for cls, poly in polygons:
            cv2.fillPoly(overlay, [poly], COLOURS[cls])
        vis = cv2.addWeighted(overlay, 0.25, img, 0.75, 0)   # light fill
        for cls, poly in polygons:
            cv2.polylines(vis, [poly], True, COLOURS[cls], 4, cv2.LINE_AA)

        scale = MAX_SIDE / max(h, w)
        vis = cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_dir / f"{label_path.stem}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])

        counts = {NAMES[c]: sum(1 for k, _ in polygons if k == c) for c in NAMES}
        print(batch, label_path.stem, counts)


# %%
