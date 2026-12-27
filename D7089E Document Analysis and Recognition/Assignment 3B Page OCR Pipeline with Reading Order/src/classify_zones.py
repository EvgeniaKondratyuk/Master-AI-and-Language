# %% Cell 1: paths, helpers, and a GT label for each zone (used only for checking)
from pathlib import Path
import json
import cv2
import numpy as np

ROOT = Path.cwd()
if ROOT.name == "src":
    ROOT = ROOT.parent
DATA = ROOT / "data" / "book564_exercise"
RESULTS = ROOT / "results"
ZONES = RESULTS / "zones"
all_pages = (DATA / "test_pages.txt").read_text().split()
debug_pages = (DATA / "debug_pages.txt").read_text().split()

def load_gt(page):
    return json.loads((DATA / "gt" / f"{page}.json").read_text())

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0

def gt_label(zone, blocks):
    """'figure' or 'text' from the best-overlapping GT block; None if no block has IoU >= 0.5."""
    best = max(blocks, key=lambda b: iou(zone, b["bbox"]))
    if iou(zone, best["bbox"]) < 0.5:
        return None
    return "figure" if best["class"] == "image" else "text"

# %% Cell 2: three measurements per zone on the debug pages; compare text and figure zones
def zone_features(gray, box):
    x0, y0, x1, y1 = box
    crop = gray[y0:y1, x0:x1]
    _, ink = cv2.threshold(crop, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)   # ink = 1
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    return {
        "ink": float(ink.mean()),                               # share of ink pixels
        "blank_rows": float((ink.mean(axis=1) < 0.02).mean()),  # share of (almost) empty rows
        "tall_cc": int((heights > 80).sum()),                   # components taller than 80 px
    }

rows = []
for page in debug_pages:
    gray = cv2.imread(str(DATA / "pages" / f"{page}.jpg"), cv2.IMREAD_GRAYSCALE)
    blocks = load_gt(page)["blocks"]
    for z in json.loads((ZONES / f"{page}.json").read_text())["zones"]:
        rows.append({"page": page, "label": gt_label(z["bbox"], blocks),
                     **zone_features(gray, z["bbox"])})

for label in ["text", "figure", None]:
    sel = [r for r in rows if r["label"] == label]
    print(f"\n{label}: {len(sel)} zones")
    for k in ["ink", "blank_rows", "tall_cc"]:
        v = np.array([r[k] for r in sel])
        print(f"  {k:10}  min {v.min():7.3f}  median {np.median(v):7.3f}  max {v.max():7.3f}")

# %% Cell 3: rule: at least one component taller than 80 px = figure. Apply to all 40 pages and check
import csv

def classify(f):
    return "figure" if f["tall_cc"] >= 1 else "text"

kinds, table = {}, []
for page in all_pages:
    gray = cv2.imread(str(DATA / "pages" / f"{page}.jpg"), cv2.IMREAD_GRAYSCALE)
    blocks = load_gt(page)["blocks"]
    zones = json.loads((ZONES / f"{page}.json").read_text())["zones"]
    kinds[page] = []
    for i, z in enumerate(zones):
        f = zone_features(gray, z["bbox"])
        pred = classify(f)
        kinds[page].append(pred)
        table.append({"page": page, "zone": i, "label": gt_label(z["bbox"], blocks), "pred": pred,
                      "ink": round(f["ink"], 3), "blank_rows": round(f["blank_rows"], 3), "tall_cc": f["tall_cc"]})

(RESULTS / "zone_kinds.json").write_text(json.dumps(kinds, indent=1))
with open(RESULTS / "zone_kinds.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(table[0]))
    w.writeheader()
    w.writerows(table)

other_pages = [p for p in all_pages if p not in debug_pages]
for name, pages in [("debug (10)", debug_pages), ("other (30)", other_pages)]:
    sel = [r for r in table if r["page"] in pages and r["label"] is not None]
    correct = sum(r["label"] == r["pred"] for r in sel)
    print(f"{name}: {correct}/{len(sel)} labelled zones correct ({correct / len(sel):.3f})")
print("wrong:", [(r["page"], r["zone"], r["label"], r["pred"]) for r in table if r["label"] and r["label"] != r["pred"]])
print("unlabelled:", [(r["page"], r["zone"], r["pred"], r["tall_cc"]) for r in table if r["label"] is None])

# %%
