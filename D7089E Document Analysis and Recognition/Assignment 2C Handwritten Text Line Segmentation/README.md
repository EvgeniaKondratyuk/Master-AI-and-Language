# Text-line segmentation with YOLO (D7089E, Assignment 2C)

Annotating historical handwritten pages (Bentham collection), training a YOLO
instance-segmentation model for text lines, and evaluating it on Bentham and on
a second collection (Simancas) to study domain shift.

Author: Evgenia Kondratyuk

## Results

| Model | Train pages | Bentham mAP@50 | mAP@75 | mAP@50:95 | Simancas mAP@50 |
|-------|-------------|----------------|--------|-----------|-----------------|
| p04   | 4           | 0.624          | 0.055  | 0.198     | –               |
| b1    | 8           | 0.757          | 0.143  | 0.302     | 0.277           |
| b2    | 16          | 0.780          | 0.165  | 0.320     | 0.250           |

Mask metrics, text-line class only (torchmetrics `MeanAveragePrecision`, `iou_type="segm"`).
The model finds most Bentham lines but rarely matches their outlines (mAP@75), and
largely fails on Simancas (different script, layout and scans).

## Folders

| Path | What it holds |
|------|---------------|
| `annotations/batch-01/`, `batch-02/` | my 20 annotated pages, YOLO polygon labels (classes: 0 text-line, 1 marginal_note, 2 stamp) |
| `annotations/images/` | the same 20 pages with the labels drawn (red text lines, blue margin notes, green stamp) |
| `annotations/split.txt` | which pages are train (16) and val (4) |
| `ANNOTATION_GUIDELINES.md` | the annotation rules |
| `weights/` | trained models: `b2_yolo26n_seg_best.pt` (final), `b1_…`, `p04_…` |
| `src/` | the scripts, in the order below |
| `notebooks/train_colab.py` | training on Google Colab (GPU) |
| `results/` | metrics (JSON), training curves (CSV), report figures |

## Steps

1. `src/select_pages.py`: draws 20 of the 100 bentham_train pages at random (seed 42), split into two batches of 10.
2. Annotation in CVAT (polygons). Batch 1 was drawn by hand; batch 2 was pre-annotated by model b1 and corrected.
3. `src/prepare_data.py`: builds the YOLO datasets (16 train / 4 val, and the 4-page subset for p04).
4. `notebooks/train_colab.py`: trains YOLO26n-seg (COCO-pretrained) on Colab, 300 epochs, 1024 px; also pre-annotates batch 2.
5. `src/evaluate.py`: mask mAP on bentham_test (33 pages) and simancas_test (3 pages), per-line IoU statistics, drawings.
6. `src/visualize_labels.py`: draws the annotations on the pages (`annotations/images/`).

## Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The course data (bentham_train, bentham_test, simancas_test) is not included; put it in `data/`.
Scripts are VS Code `# %%` cells, run from this folder.
