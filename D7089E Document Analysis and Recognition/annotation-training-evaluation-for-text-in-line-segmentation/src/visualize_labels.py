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

name = "002_579_001"
show_labels(DATA / "bentham_test/images" / f"{name}.jpg",
            DATA / "bentham_test/labels" / f"{name}.txt",
            f"gt_{name}.png")

# %%
# Pilot check: my CVAT export drawn on the training page
name = "002_541_001"
show_labels(DATA / "bentham_train" / f"{name}.jpg",
            DATA / "cvat_export/pilot/labels/train" / f"{name}.txt",
            f"pilot_{name}.png")# %%

# %%
