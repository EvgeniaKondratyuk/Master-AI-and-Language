# %% Cell 1: paths, output folders, parameters
import csv
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path.cwd()
IMAGES = ROOT / "images_B"            # the 8 course pages (not in the repository)
RESULTS = ROOT / "results"
STEPS = RESULTS / "steps"             # one figure per step, made on the design page
OVERVIEWS = RESULTS / "overviews"     # one overview per page: lines red, words blue
LINES = RESULTS / "lines"             # one image per detected line, one folder per page
for folder in (STEPS, OVERVIEWS, LINES):
    folder.mkdir(parents=True, exist_ok=True)

DESIGN_PAGE = "563a_027.jpg"          # the page used to choose the parameters

MIN_AREA = 1000     # 1f: components touching the image border and larger than this are deleted
BLOCK, C = 51, 30   # 1e: adaptive threshold (comparison only): block size, constant
RULE_FRAC = 0.1     # 2c: a rule = an ink run longer than 10% of the image width (rows) / height (columns)
GAP_FRAC = 0.005    # 2c: rule pieces closer than 0.5% of the image size are one rule
ELONG = 10          # 2d: a component at least 10x longer than thick is a line piece, not text
SPECK = 15          # 2d: components smaller than this many pixels are specks
LINE_FRAC = 0       # 3c: line threshold = LINE_FRAC x the zone's profile maximum (0 chosen over 3%)
WORD_GAP = 0.15     # 4b: an empty gap wider than WORD_GAP x line height separates two words

SHOW = "ipykernel" in sys.modules     # show figures in VS Code's interactive window, not when run as a script

def save(fig, name):
    """Save a figure to results/steps/ and show it (interactive) or close it (script)."""
    fig.savefig(STEPS / name, dpi=150, bbox_inches="tight")
    plt.show() if SHOW else plt.close(fig)
    print("saved", (STEPS / name).relative_to(ROOT))

def rgb(bw):
    """0/1 image -> white-on-black RGB image for drawing."""
    return np.dstack([bw * 255] * 3).astype(np.uint8)

print(len(list(IMAGES.glob("*.jpg"))), "pages in", IMAGES.name, "| results go to", RESULTS.relative_to(ROOT))

# %% Cell 2: helpers - runs, groups, boxes
def longest_run(v):
    """Length of the longest run of 1s in a 1-D 0/1 array."""
    d = np.diff(np.concatenate([[0], v.astype(np.int8), [0]]))   # int8: 0 - 1 = -1, not 255
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    return int((ends - starts).max()) if starts.size else 0

def line_runs(prof, thr):
    """(first, last) index of every run where prof > thr."""
    d = np.diff(np.concatenate([[0], (prof > thr).astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))

def groups(idx, max_gap=1):
    """Join neighbouring indices into (first, last) pairs: one pair per rule."""
    if idx.size == 0:
        return []
    parts = np.split(idx, np.where(np.diff(idx) > max_gap)[0] + 1)
    return [(int(p[0]), int(p[-1])) for p in parts]

def tight_box(bw, r0, r1, c0, c1):
    """Smallest box (r0, r1, c0, c1) around the ink of bw inside the zone; None if the zone is empty."""
    sub = bw[r0:r1 + 1, c0:c1 + 1]
    rows, cols = np.where(sub.any(axis=1))[0], np.where(sub.any(axis=0))[0]
    if rows.size == 0:
        return None
    return r0 + rows[0], r0 + rows[-1], c0 + cols[0], c0 + cols[-1]


# %% Cell 3: Parts 1-4 as functions (used for the design page and for all 8 pages)
def binarise(img_gray):
    """Part 1d: Otsu threshold, ink = 1."""
    T, bw = cv2.threshold(img_gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return T, bw

def remove_border_components(bw):
    """Part 1f: delete components that touch the image border and are larger than MIN_AREA."""
    H, W = bw.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    x, y, w, h, area = stats.T
    remove = ((x == 0) | (y == 0) | (x + w == W) | (y + h == H)) & (area > MIN_AREA)
    remove[0] = False                                   # label 0 is the background
    bw_clean = bw.copy()
    bw_clean[remove[labels]] = 0
    return bw_clean, remove[labels]

def find_rules(bw_clean):
    """Part 2a-c: row/column profiles and longest runs; rules = runs longer than RULE_FRAC."""
    H, W = bw_clean.shape
    row_run = np.array([longest_run(r) for r in bw_clean])
    col_run = np.array([longest_run(c) for c in bw_clean.T])
    h_rules = groups(np.where(row_run > RULE_FRAC * W)[0], GAP_FRAC * H)
    v_rules = groups(np.where(col_run > RULE_FRAC * H)[0], GAP_FRAC * W)
    return dict(row_sum=bw_clean.sum(axis=1), col_sum=bw_clean.sum(axis=0),
                row_run=row_run, col_run=col_run, h_rules=h_rules, v_rules=v_rules)

def text_only(bw_clean):
    """Part 2d: remove rules, thin line pieces and specks, so boxes are measured on text only."""
    H, W = bw_clean.shape
    _, lab, st, _ = cv2.connectedComponentsWithStats(bw_clean, connectivity=8)
    w, h, a = st[:, 2], st[:, 3], st[:, 4]
    drop = ((w > RULE_FRAC * W) | (h > RULE_FRAC * H)
            | (np.maximum(w, h) >= ELONG * np.minimum(w, h)) | (a < SPECK))
    drop[0] = False
    bw_text = bw_clean.copy()
    bw_text[drop[lab]] = 0
    return bw_text, drop[lab]

def xy_zones(bw_text, h_rules, v_rules):
    """Part 2d: X-Y tree inside the frame -> header, left column, right column (tight boxes).
    The column rule is the vertical rule nearest the page centre; the frame is its two neighbours."""
    H, W = bw_text.shape
    if len(h_rules) < 3 or len(v_rules) < 3:
        return None, f"layout not found: {len(h_rules)} horizontal, {len(v_rules)} vertical rules"
    mids = [(a + b) / 2 for a, b in v_rules]
    ci = int(np.argmin([abs(m - W / 2) for m in mids]))
    if ci == 0 or ci == len(v_rules) - 1:
        return None, "no column rule between two frame lines"
    col, hdr = v_rules[ci], h_rules[1]
    in_top, in_bot = h_rules[0][1] + 1, h_rules[-1][0] - 1
    in_left, in_right = v_rules[ci - 1][1] + 1, v_rules[ci + 1][0] - 1
    tree = {"header":       (in_top, hdr[0] - 1, in_left, in_right),
            "left column":  (hdr[1] + 1, in_bot, in_left, col[0] - 1),
            "right column": (hdr[1] + 1, in_bot, col[1] + 1, in_right)}
    zones = {name: tight_box(bw_text, *z) for name, z in tree.items()}
    return {name: z for name, z in zones.items() if z is not None}, "ok"

def tallest_zones(zones):
    """Part 3a: the two zones with the largest height (normally the two columns)."""
    return sorted(zones, key=lambda z: zones[z][1] - zones[z][0], reverse=True)[:2]

def find_lines(bw_text, zones, names, frac=LINE_FRAC):
    """Part 3b: line boxes (zone, k, r0, r1, c0, c1) from the horizontal profile of each zone."""
    lines = []
    for name in names:
        r0, r1, c0, c1 = zones[name]
        crop = bw_text[r0:r1 + 1, c0:c1 + 1]
        prof = crop.sum(axis=1)
        for k, (s, e) in enumerate(line_runs(prof, frac * prof.max())):
            cols = np.where(crop[s:e + 1].any(axis=0))[0]
            lines.append((name, k, r0 + s, r0 + e, c0 + cols[0], c0 + cols[-1]))
    return lines

def find_words(bw_text, lines):
    """Part 4b: split each line at empty gaps wider than WORD_GAP x line height.
    Returns word boxes, every empty gap (relative to line height) and the word gaps (px, relative)."""
    words, gaps_all, word_gaps = [], [], []
    for name, k, b0, b1, a0, a1 in lines:
        crop = bw_text[b0:b1 + 1, a0:a1 + 1]
        prof = crop.sum(axis=0)
        lh = b1 - b0 + 1
        empty = line_runs((prof == 0).astype(np.int8), 0)
        gaps_all += [(e - s + 1) / lh for s, e in empty]
        wide = [(s, e) for s, e in empty if e - s + 1 > WORD_GAP * lh]
        word_gaps += [(e - s + 1, (e - s + 1) / lh) for s, e in wide]
        cuts = [-1] + [c for s, e in wide for c in (s, e)] + [len(prof)]
        for x0, x1 in zip(cuts[0::2], cuts[1::2]):
            x0, x1 = x0 + 1, x1 - 1
            rows = np.where(crop[:, x0:x1 + 1].any(axis=1))[0]
            words.append((name, k, b0 + rows[0], b0 + rows[-1], a0 + x0, a0 + x1))
    return words, np.array(gaps_all), np.array(word_gaps).reshape(-1, 2)

def process(path):
    """Parts 1-4 on one page. Returns a dict with all results, or None and the reason it failed."""
    img_gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    T, bw = binarise(img_gray)
    bw_clean, _ = remove_border_components(bw)
    rules = find_rules(bw_clean)
    bw_text, _ = text_only(bw_clean)
    zones, msg = xy_zones(bw_text, rules["h_rules"], rules["v_rules"])
    if zones is None:
        return None, msg
    tallest = tallest_zones(zones)
    lines = find_lines(bw_text, zones, tallest)
    words, gaps_all, word_gaps = find_words(bw_text, lines)
    return dict(img_gray=img_gray, otsu=T, bw_clean=bw_clean, bw_text=bw_text, zones=zones,
                tallest=tallest, lines=lines, words=words, gaps_all=gaps_all, word_gaps=word_gaps,
                **rules), "ok"

# quick check on the design page: must give the same numbers as your earlier run
res, msg = process(IMAGES / DESIGN_PAGE)
print(msg, "| Otsu", res["otsu"], "| lines", len(res["lines"]), "| words", len(res["words"]))

# %% Cell 4: Part 1 - grey histogram (1c), Otsu vs adaptive (1d-e), border components removed (1f)
img_gray = cv2.imread(str(IMAGES / DESIGN_PAGE), cv2.IMREAD_GRAYSCALE)
H, W = img_gray.shape
print(DESIGN_PAGE, "size", W, "x", H)

fig, ax = plt.subplots(1, 3, figsize=(16, 5), gridspec_kw={"width_ratios": [1, 2, 2]})
ax[0].imshow(img_gray, cmap="gray", vmin=0, vmax=255)
ax[0].set_title("grey scale")
ax[0].axis("off")
for a, log in zip(ax[1:], [False, True]):
    a.hist(img_gray.ravel(), bins=256, range=(0, 256), color="0.4")
    a.set_yscale("log" if log else "linear")
    a.set_xlabel("intensity")
    a.set_ylabel("pixel count" + (" (log)" if log else ""))
    a.set_title("1c grey histogram" + (", log scale" if log else ""))
save(fig, "1c_grey_histogram.png")

T, bw = binarise(img_gray)
bw_adapt = cv2.adaptiveThreshold(img_gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, BLOCK, C)
print(f"Otsu threshold {T:.0f} | ink fraction: Otsu {bw.mean():.3f}, adaptive {bw_adapt.mean():.3f}")
fig, ax = plt.subplots(1, 2, figsize=(14, 10))
for a, img, title in zip(ax, [bw, bw_adapt], [f"1d Otsu, T = {T:.0f}", f"1e adaptive, block {BLOCK}, C = {C}"]):
    a.imshow(img, cmap="gray", vmin=0, vmax=1)
    a.set_title(title + " (ink = 1, white)")
    a.axis("off")
save(fig, "1de_otsu_vs_adaptive.png")

bw_clean, removed = remove_border_components(bw)
vis = rgb(bw_clean)
vis[removed] = [255, 0, 0]
fig = plt.figure(figsize=(8, 11))
plt.imshow(vis)
plt.title(f"1f Otsu, border components > {MIN_AREA} px removed (red)")
plt.axis("off")
save(fig, "1f_border_components_removed.png")

# %% Cell 5: Part 2 - row/column profile and longest run (2a-b), rules and X-Y zones (2c-d)
rules = find_rules(bw_clean)
rows = np.arange(H)

fig, ax = plt.subplots(1, 3, figsize=(16, 8), sharey=True)
ax[0].imshow(bw_clean, cmap="gray", aspect="auto")
ax[0].set_ylabel("row (y)")
ax[0].set_title("cleaned image")
ax[1].plot(rules["row_sum"], rows)
ax[1].set_title("2a row projection profile")
ax[1].set_xlabel("ink pixels per row")
ax[2].plot(rules["row_run"], rows, color="tab:red")
ax[2].set_title("2a longest ink run per row")
ax[2].set_xlabel("pixels")
ax[0].set_ylim(H, 0)
save(fig, "2a_rows_profile_and_longest_run.png")

fig, ax = plt.subplots(3, 1, figsize=(8, 14), sharex=True, gridspec_kw={"height_ratios": [3, 1, 1]})
ax[0].imshow(bw_clean, cmap="gray", aspect="auto")
ax[0].set_title("cleaned image")
ax[1].plot(rules["col_sum"])
ax[1].set_title("2b column projection profile")
ax[1].set_ylabel("ink pixels")
ax[2].plot(rules["col_run"], color="tab:red")
ax[2].set_title("2b longest ink run per column")
ax[2].set_ylabel("pixels")
ax[2].set_xlabel("column (x)")
save(fig, "2b_columns_profile_and_longest_run.png")
print("horizontal rules:", rules["h_rules"])
print("vertical rules:  ", rules["v_rules"])

bw_text, dropped = text_only(bw_clean)
zones, msg = xy_zones(bw_text, rules["h_rules"], rules["v_rules"])
print("X-Y tree:", msg)
for name, (r0, r1, c0, c1) in zones.items():
    print(f"  {name:13s} rows {r0}-{r1}  cols {c0}-{c1}")

fig, ax = plt.subplots(1, 2, figsize=(16, 11))
vis = rgb(bw_clean)
for a, b in rules["h_rules"]:
    cv2.rectangle(vis, (0, a), (W - 1, b), (0, 255, 0), 8)            # horizontal rules: green
for a, b in rules["v_rules"]:
    cv2.rectangle(vis, (a, 0), (b, H - 1), (0, 150, 255), 8)          # vertical rules: blue
ax[0].imshow(vis)
ax[0].set_title("2c rules: horizontal (green), vertical (blue)")
vis = rgb(bw_text)
vis[dropped] = [255, 0, 0]                                            # removed before measuring: red
PAD = 15                                                              # boxes drawn outside the text
for (r0, r1, c0, c1), color in zip(zones.values(), [(255, 255, 0), (255, 0, 255), (0, 200, 255)]):
    cv2.rectangle(vis, (c0 - PAD, r0 - PAD), (c1 + PAD, r1 + PAD), color, 6)
ax[1].imshow(vis)
ax[1].set_title("2d X-Y zones: header, left column, right column (removed parts red)")
for a in ax:
    a.axis("off")
save(fig, "2cd_rules_and_xy_zones.png")

# %% Cell 6: Part 3 - horizontal profiles (3a), lines at threshold 0 vs 3% (3b-d)
tallest = tallest_zones(zones)
fig, ax = plt.subplots(1, 4, figsize=(14, 10), gridspec_kw={"width_ratios": [3, 1, 3, 1]})
for i, name in enumerate(tallest):
    r0, r1, c0, c1 = zones[name]
    crop = bw_text[r0:r1 + 1, c0:c1 + 1]
    prof = crop.sum(axis=1)
    ax[2 * i].imshow(crop, cmap="gray", aspect="auto")
    ax[2 * i].set_title(name)
    ax[2 * i].axis("off")
    ax[2 * i + 1].plot(prof, np.arange(len(prof)))
    ax[2 * i + 1].set_ylim(len(prof), 0)
    ax[2 * i + 1].set_title("3a row profile")
    ax[2 * i + 1].set_xlabel("ink pixels")
save(fig, "3a_horizontal_profiles.png")

with open(STEPS / "3c_thresholds.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["zone", "threshold", "lines", "height_min", "height_median", "height_max"])
    for name in tallest:
        for frac in (0, 0.03):
            h = [b1 - b0 + 1 for _, _, b0, b1, _, _ in find_lines(bw_text, zones, [name], frac)]
            out.writerow([name, f"{frac:.0%}", len(h), min(h), int(np.median(h)), max(h)])
            print(f"{name:12s} threshold {frac:.0%}: {len(h)} lines, height min {min(h)}, "
                  f"median {int(np.median(h))}, max {max(h)}")

fig, ax = plt.subplots(1, 4, figsize=(18, 10))
for a, (name, frac) in zip(ax, [(n, f) for n in tallest for f in (0, 0.03)]):
    r0, r1, c0, c1 = zones[name]
    vis = rgb(bw_clean[r0:r1 + 1, c0:c1 + 1])
    boxes = find_lines(bw_text, zones, [name], frac)
    for _, _, b0, b1, a0, a1 in boxes:
        cv2.rectangle(vis, (a0 - c0, b0 - r0), (a1 - c0, b1 - r0), (255, 0, 0), 2)
    a.imshow(vis)
    a.set_title(f"{name}, threshold {frac:.0%}: {len(boxes)} lines")
    a.axis("off")
save(fig, "3bcd_line_boxes_0_vs_3pct.png")

lines = find_lines(bw_text, zones, tallest)          # chosen threshold LINE_FRAC
print(len(lines), "lines on the design page with threshold", f"{LINE_FRAC:.0%}")

# %% Cell 7: Part 4 - vertical profiles (4a), gap widths and word threshold (4b), word boxes (4c)
show = [j for j in (0, 1, 2, 60) if j < len(lines)]
fig, ax = plt.subplots(2 * len(show), 1, figsize=(12, 2.4 * len(show)),
                       gridspec_kw={"height_ratios": [1.2, 1] * len(show), "hspace": 0.08})
for i, j in enumerate(show):
    name, k, b0, b1, a0, a1 = lines[j]
    crop = bw_text[b0:b1 + 1, a0:a1 + 1]
    prof = crop.sum(axis=0)
    w = len(prof)
    ax[2 * i].imshow(crop, cmap="gray", aspect="auto", extent=(0, w, crop.shape[0], 0))
    ax[2 * i].set_xticks([])
    ax[2 * i].set_yticks([])
    ax[2 * i].set_ylabel(f"{name[0].upper()}{k}", rotation=0, labelpad=20)   # e.g. L0, R18
    ax[2 * i + 1].fill_between(np.arange(w), prof, step="mid", alpha=0.6)
    ax[2 * i + 1].set_xlim(0, w)
    ax[2 * i + 1].set_yticks([0, int(prof.max())])
    if i < len(show) - 1:
        ax[2 * i + 1].set_xticks([])
ax[-1].set_xlabel("column within the line")
fig.suptitle("4a vertical projection profile per text line")
save(fig, "4a_vertical_profiles.png")

words, gaps_all, word_gaps = find_words(bw_text, lines)
for t in (0.10, 0.15, 0.20, 0.25):
    print(f"gap threshold {t:.2f} x line height: {np.sum(gaps_all > t)} word gaps")

fig, ax = plt.subplots(1, 2, figsize=(14, 4))
ax[0].hist(gaps_all, bins=60)
ax[0].set_title("4b all empty gaps inside the lines")
ax[1].hist(gaps_all[gaps_all < 1], bins=np.arange(0, 1.0001, 0.02))
ax[1].set_yscale("log")
ax[1].set_title("4b zoom: gaps < 1 line height (log)")
for a in ax:
    a.axvline(WORD_GAP, color="k", ls="--", label=f"WORD_GAP = {WORD_GAP}")
    a.set_xlabel("gap width / line height")
    a.set_ylabel("number of gaps")
    a.legend()
save(fig, "4b_gap_widths_design_page.png")

vis = rgb(bw_clean)
for _, _, r0, r1, c0, c1 in words:
    cv2.rectangle(vis, (c0, r0), (c1, r1), (255, 0, 0), 3)
fig = plt.figure(figsize=(9, 12))
plt.imshow(vis)
plt.title(f"4c {len(words)} word boxes, WORD_GAP = {WORD_GAP}")
plt.axis("off")
save(fig, "4c_word_boxes.png")

# %% Cell 8: all 8 pages with the same parameters - summary table, line images, overviews
results = {}
with open(RESULTS / "summary.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["page", "otsu", "h_rules", "v_rules", "zones", "lines", "merged", "slivers", "words", "status"])
    for path in sorted(IMAGES.glob("*.jpg")):
        page = path.stem
        res, msg = process(path)
        if res is None:
            out.writerow([page, "", "", "", "", "", "", "", "", msg])
            print(f"{page}: FAILED, {msg}")
            continue
        results[page] = res
        hts = np.array([b1 - b0 + 1 for _, _, b0, b1, _, _ in res["lines"]])
        merged = int(np.sum(hts > 1.6 * np.median(hts)))      # much taller than a normal line
        slivers = int(np.sum(hts < 0.5 * np.median(hts)))     # much shorter than a normal line
        out.writerow([page, int(res["otsu"]), len(res["h_rules"]), len(res["v_rules"]), len(res["zones"]),
                      len(res["lines"]), merged, slivers, len(res["words"]), msg])
        print(f"{page}: Otsu {res['otsu']:.0f} | rules h {len(res['h_rules'])} v {len(res['v_rules'])} "
              f"| lines {len(res['lines'])} (merged {merged}, slivers {slivers}) | words {len(res['words'])}")

        page_lines = LINES / page                              # one image per detected line
        page_lines.mkdir(exist_ok=True)
        for zone, k, b0, b1, a0, a1 in res["lines"]:
            cv2.imwrite(str(page_lines / f"{zone.split()[0]}_{k:02d}.png"), res["img_gray"][b0:b1 + 1, a0:a1 + 1])

        vis = cv2.cvtColor(res["img_gray"], cv2.COLOR_GRAY2BGR)  # overview: lines red, words blue (BGR)
        for _, _, b0, b1, a0, a1 in res["lines"]:
            cv2.rectangle(vis, (a0, b0), (a1, b1), (0, 0, 255), 4)
        for _, _, b0, b1, a0, a1 in res["words"]:
            cv2.rectangle(vis, (a0, b0), (a1, b1), (255, 90, 0), 2)
        cv2.imwrite(str(OVERVIEWS / f"{page}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])

print(sum(len(r["lines"]) for r in results.values()), "line images in", LINES.relative_to(ROOT))

# %% Cell 9: Part 4d - gap sizes between words on all 8 pages
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
for page, r in results.items():
    ax[0].hist(r["word_gaps"][:, 0], bins=np.arange(0, 120, 2), histtype="step", label=page)
    ax[1].hist(r["gaps_all"][r["gaps_all"] < 1], bins=np.arange(0, 1.0001, 0.02), histtype="step")
all_px = np.concatenate([r["word_gaps"][:, 0] for r in results.values()])
ax[0].set_title(f"4d distance between neighbouring words, {len(results)} pages ({len(all_px)} gaps)")
ax[0].set_xlabel("gap (pixels)")
ax[0].set_ylabel("number of gaps")
ax[0].legend(fontsize=8)
ax[1].axvline(WORD_GAP, color="k", ls="--", label=f"WORD_GAP = {WORD_GAP}")
ax[1].set_yscale("log")
ax[1].set_title("4d all gaps relative to line height, per page")
ax[1].set_xlabel("gap width / line height")
ax[1].set_ylabel("number of gaps (log)")
ax[1].legend()
save(fig, "4d_gap_histogram_8_pages.png")
print("word gaps in px: median", np.median(all_px), "| 5th-95th percentile", np.percentile(all_px, [5, 95]).round(1))
# %%
