# %% Cell 1: paths, load the CRNN from external/crnn, and read the first lines of one page
from pathlib import Path
import json
import sys
import time
import cv2
import editdistance

ROOT = Path.cwd()
if ROOT.name == "src":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "external"))       # so that "import crnn" finds the course code
from crnn.recognizer import load_crnn, read_lines

DATA = ROOT / "data" / "book564_exercise"
RESULTS = ROOT / "results"
OCR = RESULTS / "ocr"                               # one JSON per page: the text of each line
OCR.mkdir(exist_ok=True)
all_pages = (DATA / "test_pages.txt").read_text().split()
debug_pages = (DATA / "debug_pages.txt").read_text().split()
lines = json.loads((RESULTS / "lines.json").read_text())

def load_gt(page):
    return json.loads((DATA / "gt" / f"{page}.json").read_text())

net = load_crnn(str(ROOT / "models" / "crnn_book564.pt"))

page = "564_1.036"
gray = cv2.imread(str(DATA / "pages" / f"{page}.jpg"), cv2.IMREAD_GRAYSCALE)
boxes = [l["bbox"] for l in lines[page]]
t = time.time()
texts = read_lines(net, gray, boxes[:8])
print(f"8 lines in {time.time() - t:.1f} s")
for b, s in zip(boxes[:8], texts):
    print(b, repr(s))

# %% Cell 2: read every line of all 40 pages once and save the texts (pages already done are skipped)
t0 = time.time()
for i, page in enumerate(all_pages, 1):
    out = OCR / f"{page}.json"
    if out.exists():
        continue
    gray = cv2.imread(str(DATA / "pages" / f"{page}.jpg"), cv2.IMREAD_GRAYSCALE)
    texts = read_lines(net, gray, [l["bbox"] for l in lines[page]])
    out.write_text(json.dumps(texts, ensure_ascii=False, indent=1))
    print(f"{i:2d}/40 {page}: {len(texts)} lines, {time.time() - t0:.0f} s so far")

# %% Cell 3: Part 2 - base order (all lines of the page top to bottom), page text and CER
def base_order(page_lines):
    """Indices of the lines sorted by their top edge, then left edge: ignores columns."""
    return sorted(range(len(page_lines)),
                  key=lambda i: (page_lines[i]["bbox"][1], page_lines[i]["bbox"][0]))

def page_result(page, order):
    texts = json.loads((OCR / f"{page}.json").read_text())
    pred = " ".join(texts[i] for i in order if texts[i])
    gt_text = load_gt(page)["text"]
    edits = editdistance.eval(pred, gt_text)
    return {"edits": edits, "gt_chars": len(gt_text), "cer": round(edits / len(gt_text), 4), "text": pred}

part2 = {page: page_result(page, base_order(lines[page])) for page in all_pages}
(RESULTS / "part2_base_order.json").write_text(json.dumps(part2, ensure_ascii=False, indent=1))

other_pages = [p for p in all_pages if p not in debug_pages]
for name, pages in [("debug (10)", debug_pages), ("other (30)", other_pages), ("all (40)", all_pages)]:
    edits = sum(part2[p]["edits"] for p in pages)
    chars = sum(part2[p]["gt_chars"] for p in pages)
    print(f"{name}: CER {edits / chars:.4f}  ({edits} edits / {chars} GT characters)")
print("worst pages:", sorted(((part2[p]["cer"], p) for p in all_pages), reverse=True)[:5])

