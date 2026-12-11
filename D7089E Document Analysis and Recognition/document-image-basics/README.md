# Document image basics: histograms, thresholding and connected components

Classical image processing for historical and printed documents: intensity histograms, thresholding, contrast stretching and connected-component analysis. The goal is to separate text from background and to segment pages into characters, words and lines.

Made during the course D7089E Document Analysis and Recognition, Luleå University of Technology (2026).

Author: Evgenia Kondratyuk 

---

## Contents

```
document-image-basics/
├── main.py             # all exercises, split into "# %%" cells
├── RESULTS.md          # parameters and results for every exercise
├── examples/           # a few figures and output images shown in RESULTS.md
├── requirements.txt
├── LICENSE             # MIT
└── README.md
```

Not in the repository (see `.gitignore`):

- `images_A/`: the input images from the course (see "Data" below)
- `figures/`: plots saved with `plt.savefig` (histograms); created when you run the script
- `results/`: output images saved with `cv2.imwrite` (binary images, components, words, lines); created when you run the script

## Exercises

| Part | Image | What is done |
|---|---|---|
| 1a–1c | `showthrough` | Histogram (log scale) with peaks and valley borders; three classes (foreground / show-through / background); thresholds for "all text" and "front side only" |
| 1d–1f | `postcardC2` | Histogram labelled for background, handwriting and print/stamp; contrast stretching 27–157 → 0–255 |
| 2a–2e | `typed_text` | Otsu threshold; connected components (8-connectivity) for characters; dilation to get words and lines |
| 2a–2e | British Library (Royal) crop | The same pipeline on a handwritten manuscript |
| 2a–2e | Joshua crop | The same pipeline, plus noise removal by component area before dilation |

## Setup

Tested on macOS with Python 3.9.6.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

In VS Code, choose the `.venv` interpreter (Cmd+Shift+P → *Python: Select Interpreter*).

## Running

Run everything at once:

```bash
python main.py
```

Or run it cell by cell: open `main.py` in VS Code and click **Run Cell** above each `# %%` line, or press Shift+Enter in the Interactive window. Figures are shown on screen and saved as PNG files in `figures/` and `results/`.

## Methods used

- Histograms with `np.bincount(..., minlength=256)`, a log y-axis and box smoothing (`np.convolve`, k = 9)
- Peaks and valleys taken as the argmax/argmin of the smoothed histogram inside search windows; Otsu's method used as a cross-check
- Global thresholding: `cv2.threshold`, with `THRESH_BINARY_INV` so text is white for component analysis
- Linear contrast stretching: p' = (p − p_min) · 255 / (p_max − p_min)
- Connected components: `cv2.connectedComponents` / `cv2.connectedComponentsWithStats`, 8-connectivity
- Dilation with rectangular kernels (`cv2.dilate`) to merge characters into words and lines

## Data

The input images come from the course material and are not included here. To run the code, put them in a folder `images_A/` next to the script, with the file names used in `main.py`.

## Use of AI tools

An AI assistant (Claude) helped with the coding and with documenting the results.

## References

- N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Trans. Systems, Man, and Cybernetics*, 9(1), 62–66, 1979.
- OpenCV: https://opencv.org · NumPy: https://numpy.org · Matplotlib: https://matplotlib.org

## License

MIT; see [LICENSE](LICENSE). The licence covers the code only, not the course images.
