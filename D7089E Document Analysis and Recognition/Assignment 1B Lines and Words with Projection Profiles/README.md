# Lines and words with projection profiles

Classical page segmentation of scanned two-column book pages: binarisation, ruling lines and an X-Y tree for the layout, then text lines and words from projection profiles. No machine learning; every step is a simple, inspectable rule.

Made during the course D7089E Document Analysis and Recognition, Luleå University of Technology (2026), Assignment 1, Option B.

Author: Evgenia Kondratyuk

---

## Contents

```
Assignment 1B Lines and Words with Projection Profiles/
├── main.py               all parts, split into "# %%" cells; parameters at the top
├── results/
│   ├── steps/            one figure per step, made on the design page 563a_027
│   ├── summary.csv       one row per page: Otsu threshold, rules, zones, lines, merged, slivers, words
│   ├── overviews/        each page with line boxes (red) and word boxes (blue)
│   └── lines/<page>/     one image per detected line (left_00.png, right_00.png, ...)
├── requirements.txt
└── README.md
```

Not in the repository: `images_B/`, the 8 course pages (see "Data").

## Method

| Part | Step | What is done | Figure in `results/steps/` |
|---|---|---|---|
| 1 | Binarisation | Grey histogram; Otsu threshold with ink = 1; adaptive (Gaussian) threshold for comparison; components touching the image border and larger than 1000 px removed | `1c_grey_histogram.png`, `1de_otsu_vs_adaptive.png`, `1f_border_components_removed.png` |
| 2 | Ruling lines and layout | Projection profile and longest ink run for every row and column; rules = runs longer than 10% of the image size; X-Y tree inside the frame: header, left column, right column | `2a_rows_profile_and_longest_run.png`, `2b_columns_profile_and_longest_run.png`, `2cd_rules_and_xy_zones.png` |
| 3 | Text lines | Horizontal projection profile inside the two tallest zones; lines = runs of rows with ink; threshold 0 compared with 3% of the maximum | `3a_horizontal_profiles.png`, `3bcd_line_boxes_0_vs_3pct.png`, `3c_thresholds.csv` |
| 4 | Words | Vertical projection profile inside each line; a word gap = an empty gap wider than 0.15 x the line height; gap histogram on all 8 pages | `4a_vertical_profiles.png`, `4b_gap_widths_design_page.png`, `4c_word_boxes.png`, `4d_gap_histogram_8_pages.png` |

The parameters were chosen on page 563a_027 and kept the same for all 8 pages:

| Parameter | Value | Used for |
|---|---|---|
| `MIN_AREA` | 1000 px | border components to delete (1f) |
| `BLOCK`, `C` | 51, 30 | adaptive threshold, comparison only (1e) |
| `RULE_FRAC` | 0.1 | a rule is an ink run longer than 10% of the width / height (2c) |
| `GAP_FRAC` | 0.005 | rule pieces closer than 0.5% of the image size are one rule (2c) |
| `ELONG`, `SPECK` | 10, 15 px | thin line pieces and specks removed before measuring boxes (2d) |
| `LINE_FRAC` | 0 | line threshold as a share of the profile maximum (3c) |
| `WORD_GAP` | 0.15 | word gap as a share of the line height (4b) |

The column rule is the vertical rule nearest the page centre, and the frame is its two neighbours. Taking "the second vertical rule" failed on pages with an extra vertical line from the book edge.

## Results (8 pages)

From `results/summary.csv`. *Merged* = a line taller than 1.6 x the page's median line height; *sliver* = shorter than 0.5 x the median.

| Page | Otsu | Rules (h / v) | Lines | Merged | Slivers | Words |
|---|---|---|---|---|---|---|
| 563a_027 | 148 | 4 / 3 | 82 | 0 | 1 | 534 |
| 563a_036 | 146 | 5 / 3 | 99 | 0 | 2 | 756 |
| 563a_041 | 149 | 4 / 3 | 89 | 0 | 3 | 645 |
| 563a_104 | 136 | 4 / 4 | 99 | 0 | 0 | 854 |
| 563a_109 | 136 | 4 / 3 | 85 | 1 | 1 | 621 |
| 563a_129 | 140 | 3 / 3 | 81 | 0 | 2 | 534 |
| 563a_137 | 143 | 3 / 4 | 106 | 0 | 3 | 700 |
| 563a_177 | 145 | 5 / 4 | 111 | 0 | 1 | 784 |
| **Total** | | | **752** | **1** | **13** | **5428** |

Word gaps on all 8 pages: median 15 px, 5th–95th percentile 9–22 px.

## Setup and running

Tested on macOS with Python 3.9.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Or open `main.py` in VS Code and run it cell by cell (**Run Cell** above each `# %%`). Run from this folder: paths are relative to it.

## Data

The 8 page images come from the course material and are not included. To run the code, put them in `images_B/` next to `main.py` (`563a_027.jpg`, ..., `563a_177.jpg`).

## References

- N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 62–66, 1979. Used through `cv2.threshold(..., cv2.THRESH_OTSU)`.
- Adaptive thresholding: `cv2.adaptiveThreshold` with `ADAPTIVE_THRESH_GAUSSIAN_C`, OpenCV, https://github.com/opencv/opencv (documentation: https://docs.opencv.org).
- OpenCV connected components: `cv2.connectedComponentsWithStats`, same repository.
- NumPy (https://numpy.org) and Matplotlib (https://matplotlib.org).
