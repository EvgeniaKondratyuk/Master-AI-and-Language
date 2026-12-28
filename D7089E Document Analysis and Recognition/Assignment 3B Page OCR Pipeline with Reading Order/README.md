# Printed page OCR pipeline with reading order

From a scanned book page to its transcription: zone detection, text/figure
classification, line segmentation, line recognition and a rule-based reading order,
evaluated with page-level character error rate (CER).

Course: D7089E Document Analysis and Recognition, Luleå University of Technology (LTU).
Author: Evgenia Kondratyuk

## Pipeline

| Step | Script | Method | Output |
| --- | --- | --- | --- |
| Zones | `src/zones.py` | YOLO detection model (one class `column`), imgsz 1024 | `results/zones/`, `results/zones_eval.csv` |
| Text or figure | `src/classify_zones.py` | figure = a connected component taller than 80 px | `results/zone_kinds.json`, `.csv` |
| Lines | `src/lines.py` | horizontal projection profile; merged runs split at profile minima | `results/lines.json` |
| Recognition | `src/recognize.py` | CRNN (CNN + BiLSTM, CTC), each line read once | `results/ocr/`, `results/part2_base_order.json` |
| Reading order | `src/reading_order.py` | columns from the page middle; full-width zones read in the left column's flow | `results/part3_*.json` |
| Evaluation | `src/evaluate.py` | page CER before and after reading order | `results/part4_cer_per_page.csv`, `results/figures/` |
| Figures | `src/figures.py` | zones by kind, detected lines, zone order (rule vs flow) on example pages | `results/figures/fig1_zones_*.jpg`, `fig2_lines_*.jpg`, `fig3_order_*.jpg` |
## Results (40 pages)

| Measure | Value |
| --- | --- |
| Zones matched to GT blocks (IoU >= 0.5) | recall 0.965, precision 0.959 |
| Text vs figure, matched zones | 419 / 419 correct |
| GT line boxes found (IoU >= 0.5) | 96.1% (debug pages), 96.8% (other pages) |
| Page CER, lines top to bottom | 0.610 |
| Page CER, with reading order | 0.032 |

## Running it

The data, models and recognizer code are course material and are not included.
Place them as follows (symbolic links are fine):

- `data/book564_exercise/` - page images and ground truth
- `models/seg1_column_s.pt`, `models/crnn_book564.pt`
- `external/crnn/` - recognizer code

Then, with Python 3.9:

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

Run the scripts in the order of the table; each one reads the previous one's output
from `results/`.
