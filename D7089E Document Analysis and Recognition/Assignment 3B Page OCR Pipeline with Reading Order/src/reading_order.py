# %% Cell 1: paths, inputs from the earlier steps, and the CER helper
from pathlib import Path
import json
import editdistance

ROOT = Path.cwd()
if ROOT.name == "src":
    ROOT = ROOT.parent
DATA = ROOT / "data" / "book564_exercise"
RESULTS = ROOT / "results"
all_pages = (DATA / "test_pages.txt").read_text().split()
debug_pages = (DATA / "debug_pages.txt").read_text().split()
lines = json.loads((RESULTS / "lines.json").read_text())

def zones_of(page):
    return [z["bbox"] for z in json.loads((RESULTS / "zones" / f"{page}.json").read_text())["zones"]]

def page_result(page, order):
    texts = json.loads((RESULTS / "ocr" / f"{page}.json").read_text())
    pred = " ".join(texts[i] for i in order if texts[i])
    gt_text = json.loads((DATA / "gt" / f"{page}.json").read_text())["text"]
    edits = editdistance.eval(pred, gt_text)
    return {"edits": edits, "gt_chars": len(gt_text), "cer": round(edits / len(gt_text), 4), "text": pred}

# %% Cell 2: reading order - columns from the page middle, then the assignment's rule
def column_of_zones(zones, used, margin=0.05):
    """'full' if a zone crosses the middle of the text area, else 'left' or 'right' by its centre."""
    x_left, x_right = min(z[0] for z in zones), max(z[2] for z in zones)
    mid, m = (x_left + x_right) / 2, margin * (x_right - x_left)
    col = {}
    for i in used:
        x0, _, x1, _ = zones[i]
        if x0 < mid - m and x1 > mid + m:
            col[i] = "full"
        else:
            col[i] = "left" if (x0 + x1) / 2 < mid else "right"
    return col

def reading_order(page, variant="rule"):
    page_lines, zones = lines[page], zones_of(page)
    used = sorted({l["zone"] for l in page_lines})              # text zones that have lines
    col = column_of_zones(zones, used)
    yc = lambda i: (zones[i][1] + zones[i][3]) / 2               # vertical centre of a zone
    full = sorted([i for i in used if col[i] == "full"], key=yc)
    left = sorted([i for i in used if col[i] == "left"], key=yc)
    right = sorted([i for i in used if col[i] == "right"], key=yc)
    if variant == "rule":                                        # full, then all left, then all right
        zone_order = full + left + right
    elif variant == "flow":                                      # full-width zones in place in the left flow
        zone_order = sorted(full + left, key=yc) + right
    else:                                                        # "bands": cut the page at full-width zones
        zone_order = []
        for b in range(len(full) + 1):
            lo = yc(full[b - 1]) if b > 0 else float("-inf")
            hi = yc(full[b]) if b < len(full) else float("inf")
            zone_order += [i for i in left if lo <= yc(i) < hi] + [i for i in right if lo <= yc(i) < hi]
            if b < len(full):
                zone_order.append(full[b])
    order = []
    for z in zone_order:                                         # inside a zone: top to bottom
        order += sorted([k for k, l in enumerate(page_lines) if l["zone"] == z],
                        key=lambda k: page_lines[k]["bbox"][1])
    return order

part2 = json.loads((RESULTS / "part2_base_order.json").read_text())
part3 = {v: {p: page_result(p, reading_order(p, v)) for p in all_pages} for v in ["rule", "flow", "bands"]}
for v in ["rule", "flow", "bands"]:
    (RESULTS / f"part3_{v}.json").write_text(json.dumps(part3[v], ensure_ascii=False, indent=1))

other_pages = [p for p in all_pages if p not in debug_pages]
for name, pages in [("debug (10)", debug_pages), ("other (30)", other_pages), ("all (40)", all_pages)]:
    row = [name]
    for label, res in [("base", part2)] + [(v, part3[v]) for v in ["rule", "flow", "bands"]]:
        e = sum(res[p]["edits"] for p in pages)
        c = sum(res[p]["gt_chars"] for p in pages)
        row.append(f"{label} {e / c:.4f}")
    print(" | ".join(row))
print("worst pages (flow):", sorted(((part3["flow"][p]["cer"], p) for p in all_pages), reverse=True)[:5])

# %%
