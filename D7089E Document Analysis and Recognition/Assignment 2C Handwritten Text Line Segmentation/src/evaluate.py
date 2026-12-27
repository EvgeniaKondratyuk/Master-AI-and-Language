# %% Cell 1: paths, and ground truth polygons -> masks
from pathlib import Path
import numpy as np
import cv2
import torch

ROOT = Path.cwd()
if ROOT.name == "src":
    ROOT = ROOT.parent
DATA = ROOT / "data"
WEIGHTS = ROOT / "weights"
RESULTS = ROOT / "results"

def gt_masks(label_path, h, w):
    """YOLO polygon label file -> bool tensor [N, H, W], one mask per text line."""
    masks = []
    for line in label_path.read_text().splitlines():
        vals = line.split()
        if len(vals) < 7 or vals[0] != "0":
            continue
        xy = np.array(vals[1:], dtype=np.float32).reshape(-1, 2) * [w, h]
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(m, [xy.round().astype(np.int32)], 1)
        masks.append(m.astype(bool))
    if not masks:
        return torch.zeros((0, h, w), dtype=torch.bool)
    return torch.from_numpy(np.stack(masks))

test_images = sorted((DATA / "bentham_test" / "images").glob("*.jpg"))
print(len(test_images), "test pages")

img = test_images[0]
h, w = cv2.imread(str(img)).shape[:2]
m = gt_masks(DATA / "bentham_test" / "labels" / f"{img.stem}.txt", h, w)
print(img.name, (h, w), "->", tuple(m.shape), "GT masks")

# %% Cell 2: predictions -> masks at the same (reduced) size as the GT
from ultralytics import YOLO

SCALE = 0.25   # evaluate at 1/4 resolution to keep memory small

def polys_to_masks(polys, h, w):
    """List of normalized polygons (each [K, 2]) -> bool tensor [N, h, w]."""
    out = torch.zeros((len(polys), h, w), dtype=torch.bool)
    for i, p in enumerate(polys):
        if len(p) < 3:
            continue
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(m, [(p * [w, h]).round().astype(np.int32)], 1)
        out[i] = torch.from_numpy(m.astype(bool))
    return out

def predict_page(model, image_path, conf=0.001):
    """Run the model on one page; return masks, scores, labels for class 0 only."""
    r = model.predict(image_path, imgsz=1024, conf=conf, verbose=False)[0]
    h, w = r.orig_shape
    eh, ew = round(h * SCALE), round(w * SCALE)
    if r.masks is None:
        return (torch.zeros((0, eh, ew), dtype=torch.bool),
                torch.zeros(0), torch.zeros(0, dtype=torch.long))
    keep = (r.boxes.cls == 0).cpu()
    polys = [p for p, k in zip(r.masks.xyn, keep.tolist()) if k]
    scores = r.boxes.conf.cpu()[keep]
    masks = polys_to_masks(polys, eh, ew)
    return masks, scores, torch.zeros(len(scores), dtype=torch.long)

model = YOLO(WEIGHTS / "b2_yolo26n_seg_best.pt")
pm, ps, pl = predict_page(model, img)
eh, ew = round(h * SCALE), round(w * SCALE)
gm = gt_masks(DATA / "bentham_test" / "labels" / f"{img.stem}.txt", eh, ew)
print("pred:", tuple(pm.shape), "  with score >= 0.5:", int((ps >= 0.5).sum()))
print("GT:  ", tuple(gm.shape))

# %% Cell 3: mAP@50, @75, @50:95 on bentham_test (masks, class text-line)
from torchmetrics.detection import MeanAveragePrecision
import json
import time

def evaluate(weights, split="bentham_test"):
    model = YOLO(weights)
    metric = MeanAveragePrecision(iou_type="segm")
    pages = sorted((DATA / split / "images").glob("*.jpg"))
    t0 = time.time()
    for p in pages:
        pm, ps, pl = predict_page(model, p)
        eh, ew = pm.shape[1:]
        gm = gt_masks(DATA / split / "labels" / f"{p.stem}.txt", eh, ew)
        metric.update([{"masks": pm, "scores": ps, "labels": pl}],
                      [{"masks": gm, "labels": torch.zeros(len(gm), dtype=torch.long)}])
    r = metric.compute()
    print(f"{Path(weights).stem}: {len(pages)} pages, {time.time() - t0:.0f} s")
    return {k: round(r[k].item(), 3) for k in ["map_50", "map_75", "map", "mar_100"]}

test_scores = {}
for name in ["b1_yolo26n_seg_best", "b2_yolo26n_seg_best"]:
    test_scores[name] = evaluate(WEIGHTS / f"{name}.pt")
    print(test_scores[name])

(RESULTS / "bentham_test_metrics.json").write_text(json.dumps(test_scores, indent=2))

# %% Cell 4: GT (green) vs predictions (red = text-line, blue = marginal_note) on one page
COLORS = {0: (0, 0, 255), 1: (255, 0, 0), 2: (0, 140, 255)}   # BGR

def show_pred_vs_gt(weights, image_path, conf=0.5):
    model = YOLO(weights)
    r = model.predict(image_path, imgsz=1024, conf=conf, verbose=False)[0]
    img = cv2.imread(str(image_path))
    h, w = img.shape[:2]
    label = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
    for line in label.read_text().splitlines():
        vals = line.split()
        xy = (np.array(vals[1:], dtype=np.float32).reshape(-1, 2) * [w, h]).astype(np.int32)
        cv2.polylines(img, [xy], True, (0, 200, 0), 6)
    if r.masks is not None:
        for c, p in zip(r.boxes.cls.int().tolist(), r.masks.xy):
            if len(p) >= 3:
                cv2.polylines(img, [p.astype(np.int32)], True, COLORS[c], 4)
    out = RESULTS / f"pred_vs_gt_{Path(weights).stem}_{image_path.stem}_conf{conf}.jpg"
    cv2.imwrite(str(out), img)
    print("saved", out.relative_to(ROOT))

show_pred_vs_gt(WEIGHTS / "b2_yolo26n_seg_best.pt", test_images[0])

# %% Cell 5: per-line IoU and area ratio (prediction area / GT area), conf >= 0.5
def line_stats(weights, split="bentham_test", conf=0.5):
    model = YOLO(weights)
    ious, ratios = [], []
    for p in sorted((DATA / split / "images").glob("*.jpg")):
        pm, _, _ = predict_page(model, p, conf=conf)
        gm = gt_masks(DATA / split / "labels" / f"{p.stem}.txt", *pm.shape[1:])
        if len(gm) == 0:
            continue
        if len(pm) == 0:
            ious += [0.0] * len(gm)
            continue
        g, q = gm.flatten(1).float(), pm.flatten(1).float()
        inter = g @ q.T
        union = g.sum(1, keepdim=True) + q.sum(1) - inter
        best = (inter / union).max(1)
        ious += best.values.tolist()
        matched = best.values >= 0.1
        ratios += (q.sum(1)[best.indices] / g.sum(1))[matched].tolist()
    ious, ratios = np.array(ious), np.array(ratios)
    print(f"{Path(weights).stem}: {len(ious)} GT lines | median IoU {np.median(ious):.2f} | "
          f"IoU>=0.5: {(ious >= 0.5).mean():.0%} | IoU>=0.75: {(ious >= 0.75).mean():.0%} | "
          f"missed (IoU<0.1): {(ious < 0.1).mean():.0%} | median area pred/GT: {np.median(ratios):.2f}")
    return ious, ratios

ious_b2, ratios_b2 = line_stats(WEIGHTS / "b2_yolo26n_seg_best.pt")

# %% Cell 6: per page - GT lines, confident predictions, median IoU, missed lines, area ratio
def page_stats(weights, split="bentham_test", conf=0.5):
    model = YOLO(weights)
    rows = []
    for p in sorted((DATA / split / "images").glob("*.jpg")):
        pm, _, _ = predict_page(model, p, conf=conf)
        gm = gt_masks(DATA / split / "labels" / f"{p.stem}.txt", *pm.shape[1:])
        if len(gm) == 0 or len(pm) == 0:
            rows.append((p.stem, len(gm), len(pm), 0.0, len(gm), float("nan")))
            continue
        g, q = gm.flatten(1).float(), pm.flatten(1).float()
        inter = g @ q.T
        iou = inter / (g.sum(1, keepdim=True) + q.sum(1) - inter)
        best = iou.max(1)
        ratio = (q.sum(1)[best.indices] / g.sum(1))[best.values >= 0.1]
        rows.append((p.stem, len(gm), len(pm), best.values.median().item(),
                     int((best.values < 0.1).sum()),
                     ratio.median().item() if len(ratio) else float("nan")))
    rows.sort(key=lambda r: r[3])
    print(f"{'page':14} {'GT':>3} {'pred':>4} {'medIoU':>6} {'missed':>6} {'area':>5}")
    for r in rows:
        print(f"{r[0]:14} {r[1]:3d} {r[2]:4d} {r[3]:6.2f} {r[4]:6d} {r[5]:5.2f}")
    return rows

rows_b2 = page_stats(WEIGHTS / "b2_yolo26n_seg_best.pt")


# %% Cell 7: draw the worst pages and the best one
b2 = WEIGHTS / "b2_yolo26n_seg_best.pt"
for stem in ["035_321_001", "071_030_001", "035_327_001", "072_050_003"]:
    show_pred_vs_gt(b2, DATA / "bentham_test" / "images" / f"{stem}.jpg")

# %% Cell 8: simancas_test - mAP for b1 and b2, per-line and per-page stats (b2), drawings
SPLIT = "simancas_test"
sim_pages = sorted((DATA / SPLIT / "images").glob("*.jpg"))
print(len(sim_pages), "pages:", [p.name for p in sim_pages])

sim_scores = {}
for name in ["b1_yolo26n_seg_best", "b2_yolo26n_seg_best"]:
    sim_scores[name] = evaluate(WEIGHTS / f"{name}.pt", split=SPLIT)
    print(sim_scores[name])
(RESULTS / "simancas_test_metrics.json").write_text(json.dumps(sim_scores, indent=2))

ious_sim, ratios_sim = line_stats(b2, split=SPLIT)
rows_sim = page_stats(b2, split=SPLIT)
for p in sim_pages:
    show_pred_vs_gt(b2, p)

# %% Cell 9: what does b2 predict on Simancas? predictions per class at two confidence levels
model_b2 = YOLO(b2)
for p in sim_pages:
    r = model_b2.predict(p, imgsz=1024, conf=0.1, verbose=False)[0]
    pairs = list(zip(r.boxes.cls.int().tolist(), r.boxes.conf.tolist()))
    for t in (0.1, 0.5):
        counts = {model_b2.names[c]: sum(1 for k, s in pairs if k == c and s >= t)
                  for c in model_b2.names}
        print(f"{p.stem:24} conf>={t}: {counts}")

# %% Cell 10: Simancas at conf >= 0.1 - per-line stats and drawings
ious_sim01, ratios_sim01 = line_stats(b2, split=SPLIT, conf=0.1)
for p in sim_pages:
    show_pred_vs_gt(b2, p, conf=0.1)

# %% Cell 11: learning curve - bentham_test mAP for 4, 8 and 16 training pages
metrics_file = RESULTS / "bentham_test_metrics.json"
test_scores = json.loads(metrics_file.read_text())
test_scores["p04_yolo26n_seg_best"] = evaluate(WEIGHTS / "p04_yolo26n_seg_best.pt")
metrics_file.write_text(json.dumps(test_scores, indent=2))

for name, n in [("p04_yolo26n_seg_best", 4), ("b1_yolo26n_seg_best", 8), ("b2_yolo26n_seg_best", 16)]:
    print(f"{n:2d} pages:", test_scores[name])

# %% Cell 12: report figures - smaller copies of the chosen drawings, plus one close-up
FIG = RESULTS / "figures"
FIG.mkdir(exist_ok=True)
chosen = {
    "fig1_bentham_best_072_050_003.jpg": "pred_vs_gt_b2_yolo26n_seg_best_072_050_003.jpg",
    "fig2_bentham_worst_035_321_001.jpg": "pred_vs_gt_b2_yolo26n_seg_best_035_321_001.jpg",
    "fig3_simancas_AGS_CCA_CED_0256_0065_conf0.1.jpg": "pred_vs_gt_b2_yolo26n_seg_best_AGS_CCA_CED_0256_0065_conf0.1.jpg",
}
for new, old in chosen.items():
    img = cv2.imread(str(RESULTS / old))
    h, w = img.shape[:2]
    small = cv2.resize(img, (round(w * 1600 / h), 1600), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(FIG / new), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(new, small.shape[1], "x", small.shape[0])

# close-up of five lines on the best page, at full resolution
img = cv2.imread(str(RESULTS / chosen["fig1_bentham_best_072_050_003.jpg"]))
h, w = img.shape[:2]
crop = img[int(0.20 * h):int(0.36 * h), int(0.06 * w):int(0.72 * w)]
cv2.imwrite(str(FIG / "fig1b_closeup_072_050_003.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
print("fig1b_closeup", crop.shape[1], "x", crop.shape[0])

# %%
