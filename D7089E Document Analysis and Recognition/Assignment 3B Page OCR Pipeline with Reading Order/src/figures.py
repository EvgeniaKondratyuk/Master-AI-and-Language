"""Report figures for Parts 1 and 3: zones, text/figure decision, lines and reading order.

Reads:  data/book564_exercise/{pages,gt}/, results/zones/, results/zone_kinds.json,
        results/lines.json (made by zones.py, classify_zones.py and lines.py)
Writes: results/figures/fig1_zones_<page>.jpg   GT blocks (green), detected zones: text (blue), figure (orange)
        results/figures/fig2_lines_<page>.jpg   detected text lines, alternating red / blue
        results/figures/fig3_order_<page>.jpg   zone reading order: assignment rule (left) vs "flow" (right)
Run from the project folder (or src/) after the scripts above; VS Code "# %%" cells.
"""

# %% Cell 1: paths and inputs
from pathlib import Path
import json
import cv2
import numpy as np

ROOT = Path.cwd()
if ROOT.name == "src":
    ROOT = ROOT.parent
DATA = ROOT / "data" / "book564_exercise"
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)

kinds = json.loads((RESULTS / "zone_kinds.json").read_text())
lines = json.loads((RESULTS / "lines.json").read_text())
MAX_H = 1600    # figures are scaled to this height (pages are 2550 px tall)

GREEN, BLUE, ORANGE, RED = (0, 160, 0), (200, 90, 20), (0, 140, 255), (40, 40, 220)   # BGR


def page_image(page):
    return cv2.imread(str(DATA / "pages" / f"{page}.jpg"))


def zones_of(page):
    return [z["bbox"] for z in json.loads((RESULTS / "zones" / f"{page}.json").read_text())["zones"]]


def save(img, name):
    scale = MAX_H / img.shape[0]
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(FIG / name), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("saved", (FIG / name).relative_to(ROOT))


# %% Cell 2: Part 1a/1b - GT blocks, detected zones and the text/figure decision on one page
def draw_zones(page):
    img = page_image(page)
    for blk in json.loads((DATA / "gt" / f"{page}.json").read_text())["blocks"]:
        x0, y0, x1, y1 = map(int, blk["bbox"])
        cv2.rectangle(img, (x0, y0), (x1, y1), GREEN, 9)               # GT block: thick green
    for i, (box, kind) in enumerate(zip(zones_of(page), kinds[page])):
        x0, y0, x1, y1 = box
        colour = BLUE if kind == "text" else ORANGE
        cv2.rectangle(img, (x0, y0), (x1, y1), colour, 4)               # zone: thin, by kind
        cv2.putText(img, kind, (x0 + 8, y0 + 34), cv2.FONT_HERSHEY_SIMPLEX, 1.1, colour, 3)
    save(img, f"fig1_zones_{page}.jpg")


draw_zones("564_1.036")


# %% Cell 3: Part 1b - the detected text lines on one page (alternating colours show where lines split)
def draw_lines(page):
    img = page_image(page)
    for k, line in enumerate(lines[page]):
        x0, y0, x1, y1 = line["bbox"]
        cv2.rectangle(img, (x0, y0), (x1, y1), RED if k % 2 == 0 else BLUE, 3)
    save(img, f"fig2_lines_{page}.jpg")


draw_lines("564_1.036")


# %% Cell 4: Part 3 - zone reading order, the assignment's rule vs the "flow" variant
# (same column logic as reading_order.py: a zone crossing the middle of the text area is full-width)
def zone_orders(page, margin=0.05):
    zones = zones_of(page)
    used = sorted({l["zone"] for l in lines[page]})
    x_left, x_right = min(z[0] for z in zones), max(z[2] for z in zones)
    mid, m = (x_left + x_right) / 2, margin * (x_right - x_left)
    yc = lambda i: (zones[i][1] + zones[i][3]) / 2
    col = {i: "full" if zones[i][0] < mid - m and zones[i][2] > mid + m
           else ("left" if (zones[i][0] + zones[i][2]) / 2 < mid else "right") for i in used}
    full = sorted([i for i in used if col[i] == "full"], key=yc)
    left = sorted([i for i in used if col[i] == "left"], key=yc)
    right = sorted([i for i in used if col[i] == "right"], key=yc)
    return zones, {"rule": full + left + right, "flow": sorted(full + left, key=yc) + right}


def draw_order(page):
    zones, orders = zone_orders(page)
    panels = []
    for name in ["rule", "flow"]:
        img = page_image(page)
        R = 60                                                          # radius of the number circles
        centres = []
        for i in orders[name]:
            x0, y0, x1, y1 = zones[i]
            cv2.rectangle(img, (x0, y0), (x1, y1), BLUE, 5)
            centres.append(np.array([(x0 + x1) // 2, (y0 + y1) // 2]))
        for a, b in zip(centres, centres[1:]):                          # arrows first, stopping at the circles
            d = (b - a) / max(np.linalg.norm(b - a), 1)
            cv2.arrowedLine(img, tuple((a + d * R).astype(int)), tuple((b - d * R).astype(int)),
                            RED, 7, tipLength=25 / max(np.linalg.norm(b - a), 1))
        for n, c in enumerate(centres, 1):                              # then the numbers on top
            cv2.circle(img, tuple(int(v) for v in c), R, RED, -1)
            cv2.putText(img, str(n), (int(c[0]) - 22, int(c[1]) + 24), cv2.FONT_HERSHEY_SIMPLEX, 2.2,
                        (255, 255, 255), 6)
        cv2.putText(img, name, (60, 110), cv2.FONT_HERSHEY_SIMPLEX, 3, RED, 8)
        panels.append(img)
    save(np.hstack(panels), f"fig3_order_{page}.jpg")


draw_order("564_1.089")


