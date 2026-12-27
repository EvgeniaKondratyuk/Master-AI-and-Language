# Results

Run `main.py` to produce all figures and output images (saved in `figures/` and `results/`, not included here). A few of them are shown below as examples, from `examples/`.

---

## Part 1: Histograms and thresholding

### 1a–1b · `showthrough`: three intensity classes

![Smoothed histogram of showthrough (log scale) with peaks and valley borders](examples/img1_hist.png)

**Results**
- Histogram smoothed with a box filter (k = 9) and plotted on a log y-axis
- Peaks (argmax): **74** (foreground ink), **182** (show-through), **246** (background paper)
- Valley borders (argmin in windows 100–160 and 190–235): **t1 = 108**, **t2 = 193**
- Cross-check, Otsu applied twice: **125** and **189**
- Classes: foreground 0–108 · show-through 108–193 · background 193–255

### 1c · Thresholds: all text vs. front side only

![All text, T = 193](examples/img1_all_text.png)
![Front side only, T = 108](examples/img1_front_only.png)

**Results**
- All text (front + show-through): **T = t2 = 193**
- Front side only: **T = t1 = 108**

### 1d–1e · `postcardC2`: labelled histogram

![Labelled histogram of postcardC2](examples/img2_hist.png)

**Results**
- Gray range **27–157**; one dominant peak near **~147** (paper); no clear valleys, only a "knee" around 110–120
- Measured patches (rows, columns):
  - paper (440:470, 270:370)
  - handwriting "Leuben" (310:360, 520:640)
  - stamp (120:220, 660:760)
  - printed line (400:410, 470:730)
- Borders: `b_paper` = 5th percentile of the paper patch; `b_ink` = midpoint of the handwriting and print/stamp medians

### 1f · Contrast stretching

![Stretched postcard histogram](examples/fig2_stretched.png)

**Results**
- 27–157 mapped to 0–255 with p' = (p − 27) · 255 / 130 (factor ≈ 1.96)
- The new histogram has regular **gaps** (a "comb")

---

## Part 2: Characters, words and lines

### Image 3 · `typed_text`

![Characters: connected components](examples/img3_components.png)
![Words: dilation 5 × 7](examples/img3_words.png)
![Lines: dilation 3 × 25](examples/img3_lines.png)

**2a–2b: Threshold**
- Otsu: **T = 155**

**2c: Characters** (no dilation, 8-connectivity)
- **191** components
- Touching letters counted as one: "So", "ma" (several places), "ts" in *incidents*, "po" in *upon*
- Broken letters counted as several: "W" in *Which*, "s" in *hardship*
- i/j dots and the two parts of ";" are separate components

**2d: Words**
- Ground truth: 42 words
- Width sweep at height 3: 3 → 54 · 5 → 50 · 7 → 46 · 9 → 18 · 11 → 11
- Height sweep at width 7: 3 → 46 · 5 → 43 · 7 → 41
- **Chosen 5 × 7 → 43** = 42 − 2 merges ("his mind", "or fear;") + 3 pieces at the bottom edge

**2e: Lines**
- Tall kernels (10 and 15 rows) → 1–3 components (lines merge together)
- 1 × 15/25/40 → 14/11/10 · 3 × 15/25/40 → 10/8/8
- **Chosen 3 × 25 → 8** = 6 lines + 2 pieces at the bottom edge

### Image 4 · British Library (Royal) crop

![Words: dilation 10 × 16](examples/img4_words.png)

**Results**
- Threshold **T = 173**; specks and hairlines remain
- Characters: **131** components (minims split; cursive joins merge letters; noise)
- Words at height 10, widths 10/12/14/16/18/20/30/40 → 36/30/23/21/17/15/6/3
- **Chosen 10 × 16 → 21** (errors: "liures de" merged; a line-filler stroke; specks)
- Lines: **10 × 40 → 3**; heights 15/20/25 at width 40 → 1 (all merged)

### Image 5 · Joshua crop

![Lines: dilation 1 × 30](examples/img5_lines_1x30.png)

**Results**
- Threshold **T = 109**
- Characters: **154** components (noise, abbreviation marks, joined letters)
- Noise removal by area: min_area 7/15/25/40 → 97/92/86/80; **chosen 25**
- Words without cleaning, 5 × 14 → 25 (whole columns merge)
- Words after cleaning: 1 × 8/11/14 → 33/28/19 · 3 × 8/11/14 → 28/24/17 (3 × 14 already gives lines)
- **Chosen 3 × 8 → 28** (merges: "ceteris scdz", "bris Salomōis", "mel palipomenō"; marks and dots stay separate)
- Lines: 1 × 20/30/40 → 18/16/15 · 3 × 20/30/40 → 14/10/8
- **Chosen 1 × 30 → 16** (5 of 6 lines right; left lines 2–3 touch through the "g" descender and the mark over "cō"); 3 × 30 merged the left column
