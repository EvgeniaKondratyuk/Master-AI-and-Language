# %% Cell 1: paths, helpers, and the zone decisions from Part 1b-1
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
PAGES_DIR = RESULTS / "pages"
all_pages = (DATA / "test_pages.txt").read_text().split()
debug_pages = (DATA / "debug_pages.txt").read_text().split()
kinds = json.loads((RESULTS / "zone_kinds.json").read_text())

def load_gt(page):
    return json.loads((DATA / "gt" / f"{page}.json").read_text())

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0

# %% Cell 2: lines inside one text zone from the horizontal projection profile; try on one page
from scipy.signal import find_peaks

LINE_H = 26   # typical text-line height on these pages, in px (normal runs measure 22-27)

def lines_in_zone(gray, box, min_ink=0.01, min_h=8, line_h=LINE_H):
    x0, y0, x1, y1 = box
    _, ink = cv2.threshold(gray[y0:y1, x0:x1], 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    profile = ink.mean(axis=1)
    on = profile > min_ink                   # rows that contain text
    runs, start = [], None
    for y, v in enumerate(on):
        if v and start is None:
            start = y
        elif not v and start is not None:
            runs.append([start, y])
            start = None
    if start is not None:
        runs.append([start, len(on)])

    smooth = np.convolve(profile, np.ones(5) / 5, mode="same")
    split = []        # a run taller than 1.5 lines = merged lines: cut it at the profile's low points
    for a, e in runs:
        if e - a > 1.5 * line_h:
            lows, _ = find_peaks(-smooth[a:e], distance=int(0.7 * line_h))
            cuts = [a] + [a + int(m) for m in lows if 0.5 * line_h < m < (e - a) - 0.5 * line_h] + [e]
            split += [[cuts[i], cuts[i + 1]] for i in range(len(cuts) - 1)]
        else:
            split.append([a, e])

    merged = []       # a thin run right after a line (a broken descender) joins that line
    for r in split:
        if r[1] - r[0] < min_h and merged and r[0] - merged[-1][1] < 6:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    lines = []
    for a, e in merged:
        if e - a < min_h:                    # other thin runs (specks) are dropped
            continue
        cols = np.where(ink[a:e].any(axis=0))[0]
        lines.append([x0 + int(cols[0]), y0 + a, x0 + int(cols[-1]) + 1, y0 + e])
    return lines

# %% Cell 3: all 40 pages - lines in every text zone, duplicates removed, compared with GT line boxes
def area(b):
    return (b[2] - b[0]) * (b[3] - b[1])

def overlap_small(a, b):
    """Intersection divided by the smaller box's area (1.0 = one box lies inside the other)."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min(area(a), area(b))
    return ix * iy / small if small else 0.0

def match_count(pred, gt_boxes, thr=0.5):
    """Number of one-to-one pairs with IoU >= thr, highest IoU first."""
    pairs = sorted(((iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt_boxes)), reverse=True)
    used_p, used_g = set(), set()
    for v, i, j in pairs:
        if v < thr:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
    return len(used_p)

all_lines, rows = {}, []
for page in all_pages:
    gray = cv2.imread(str(DATA / "pages" / f"{page}.jpg"), cv2.IMREAD_GRAYSCALE)
    zones = json.loads((ZONES / f"{page}.json").read_text())["zones"]
    kept = []                                   # one dict per line: its box and its zone
    for zi, (z, kind) in enumerate(zip(zones, kinds[page])):
        if kind != "text":
            continue
        for box in lines_in_zone(gray, z["bbox"]):
            dup = next((k for k in kept if overlap_small(box, k["bbox"]) > 0.6), None)
            if dup is None:
                kept.append({"bbox": box, "zone": zi})
            elif area(box) > area(dup["bbox"]):
                dup["bbox"] = box               # keep the larger (more complete) copy
    all_lines[page] = kept
    gt = load_gt(page)
    gt_boxes = [l["bbox"] for l in gt["lines"]]
    gt_text_lines = sum(len(r["text"].split("\n")) for r in gt["reading_order"])
    rows.append((page, len(kept), gt_text_lines, len(gt_boxes),
                 match_count([k["bbox"] for k in kept], gt_boxes)))

(RESULTS / "lines.json").write_text(json.dumps(all_lines))

other_pages = [p for p in all_pages if p not in debug_pages]
for name, pages in [("debug (10)", debug_pages), ("other (30)", other_pages)]:
    sel = [r for r in rows if r[0] in pages]
    found, text_lines, boxes, matched = (sum(r[k] for r in sel) for k in (1, 2, 3, 4))
    print(f"{name}: found {found} lines | GT text has {text_lines} lines | "
          f"{matched} of {boxes} GT boxes matched (recall {matched / boxes:.3f})")
print("lowest recall:", sorted(rows, key=lambda r: r[4] / max(r[3], 1))[:5])

# %%
