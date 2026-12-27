# %% Cell 1: paths, page lists, and the zone model on one page
from pathlib import Path
import json
import cv2
from ultralytics import YOLO

ROOT = Path.cwd()
if ROOT.name == "src":
    ROOT = ROOT.parent
DATA = ROOT / "data" / "book564_exercise"
RESULTS = ROOT / "results"
ZONES = RESULTS / "zones"          # one JSON per page with the detected zones
PAGES_DIR = RESULTS / "pages"      # drawings (git-ignored)
ZONES.mkdir(parents=True, exist_ok=True)
PAGES_DIR.mkdir(parents=True, exist_ok=True)

all_pages = (DATA / "test_pages.txt").read_text().split()
debug_pages = (DATA / "debug_pages.txt").read_text().split()
print(len(all_pages), "pages,", len(debug_pages), "debug pages")

model = YOLO(str(ROOT / "models" / "seg1_column_s.pt"))
page = debug_pages[0]
r = model.predict(str(DATA / "pages" / f"{page}.jpg"), imgsz=1024, conf=0.25, verbose=False)[0]
print(page, r.orig_shape, "->", len(r.boxes), "zones")
for box, conf in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
    print([round(v) for v in box], round(conf, 2))

# %% Cell 2: compare the zones with the GT blocks on this page, and draw both
def load_gt(page):
    return json.loads((DATA / "gt" / f"{page}.json").read_text())

def iou(a, b):
    """Intersection over union of two boxes [x0, y0, x1, y1]."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0

gt = load_gt(page)
pred = [[round(v) for v in b] for b in r.boxes.xyxy.tolist()]
for blk in gt["blocks"]:
    best = max(pred, key=lambda p: iou(p, blk["bbox"]))
    print(f'{blk["class"]:9} {[round(v) for v in blk["bbox"]]}  best IoU {iou(best, blk["bbox"]):.2f}')

img = cv2.imread(str(DATA / "pages" / f"{page}.jpg"))
for blk in gt["blocks"]:
    x0, y0, x1, y1 = map(int, blk["bbox"])
    cv2.rectangle(img, (x0, y0), (x1, y1), (0, 180, 0), 6)   # GT: green, thick
for x0, y0, x1, y1 in pred:
    cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 255), 3)   # prediction: red, thin
cv2.imwrite(str(PAGES_DIR / f"zones_{page}.jpg"), img)
print("saved", (PAGES_DIR / f"zones_{page}.jpg").relative_to(ROOT))

# %% Cell 3: all 40 pages - detect zones, save one JSON per page, match with GT blocks
import csv

def match(pred, gt_boxes, thr=0.5):
    """One-to-one matching, highest IoU first. Returns a list of (pred index, gt index, iou)."""
    pairs = sorted(((iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt_boxes)),
                   reverse=True)
    used_p, used_g, out = set(), set(), []
    for v, i, j in pairs:
        if v < thr:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        out.append((i, j, v))
    return out

rows = []
for page in all_pages:
    r = model.predict(str(DATA / "pages" / f"{page}.jpg"), imgsz=1024, conf=0.25, verbose=False)[0]
    h, w = r.orig_shape
    zones = [{"bbox": [round(v) for v in b], "conf": round(c, 3)}
             for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
    (ZONES / f"{page}.json").write_text(
        json.dumps({"page": page, "width": w, "height": h, "zones": zones}, indent=1))
    gt_boxes = [b["bbox"] for b in load_gt(page)["blocks"]]
    m = match([z["bbox"] for z in zones], gt_boxes)
    mean_iou = sum(v for *_, v in m) / len(m) if m else 0.0
    rows.append([page, len(gt_boxes), len(zones), len(m), round(mean_iou, 3)])

with open(RESULTS / "zones_eval.csv", "w", newline="") as f:
    csv.writer(f).writerows([["page", "gt_blocks", "zones", "matched", "mean_iou"]] + rows)

n_gt, n_pred, n_match = (sum(r[k] for r in rows) for k in (1, 2, 3))
print(f"GT blocks {n_gt}, zones {n_pred}, matched (IoU >= 0.5) {n_match}")
print(f"recall {n_match / n_gt:.3f}, precision {n_match / n_pred:.3f}")
print("pages where something is unmatched:")
for p, g, z, mm, mi in rows:
    if mm < g or mm < z:
        print(f"  {p}: GT {g}, zones {z}, matched {mm}, mean IoU {mi:.2f}")

# %% Cell 4: draw GT blocks (green) and detected zones (red) for any page
def draw_zones(page):
    img = cv2.imread(str(DATA / "pages" / f"{page}.jpg"))
    for blk in load_gt(page)["blocks"]:
        x0, y0, x1, y1 = map(int, blk["bbox"])
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 180, 0), 6)
        cv2.putText(img, blk["class"], (x0, y0 + 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 140, 0), 2)
    for z in json.loads((ZONES / f"{page}.json").read_text())["zones"]:
        x0, y0, x1, y1 = z["bbox"]
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 255), 3)
    out = PAGES_DIR / f"zones_{page}.jpg"
    cv2.imwrite(str(out), img)
    return out

for p in ["564_1.376", "564_1.036"]:
    print("saved", draw_zones(p).relative_to(ROOT))

# %%
