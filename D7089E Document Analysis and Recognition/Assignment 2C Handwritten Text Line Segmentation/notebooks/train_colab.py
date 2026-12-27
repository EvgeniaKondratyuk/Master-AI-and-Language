'''Training on Google Colab for Assignment 2C (YOLO text-line segmentation).

Run in a Colab notebook with a GPU (Runtime > Change runtime type > T4 GPU).
Each block below is one notebook cell; run from top to bottom.
Cells 4-8 are the steps in the order they were done for the assignment;
run only the one you need.

What this script does
---------------------
1. Trains three YOLO26n-seg models (pretrained on COCO) on my annotated
   Bentham pages, each from the same starting weights and with the same
   settings, so the models differ only in their training data:

   | Model | Dataset zip on Drive    | Train / val pages | Epochs |
   |-------|-------------------------|-------------------|--------|
   | b1    | yolo_bentham_b1.zip     | 8 / 2 (batch 1)   | 100, then 300 |
   | b2    | yolo_bentham_b2.zip     | 16 / 4 (batches 1+2) | 300 |
   | p04   | yolo_bentham_p04.zip    | 4 / 4             | 300    |

   The 100-epoch b1 run underfitted (losses flat until about epoch 60) and
   was not used further; the 300-epoch b1 is the model called "b1".
2. Uses b1 to pre-annotate the 10 pages of batch 2, writes the result as a
   zip that CVAT imports ("Ultralytics YOLO Segmentation 1.0"), so the pages
   only have to be corrected, not drawn from scratch.

Inputs (Google Drive, folder DAR_2C/)
-------------------------------------
- yolo_bentham_b1.zip, yolo_bentham_b2.zip, yolo_bentham_p04.zip:
  datasets built on the Mac by src/prepare_data.py and zipped.
- batch-02/*.jpg: the 10 unannotated pages of batch 2 (for pre-annotation).

Outputs (Google Drive, folder DAR_2C/runs/<run name>/)
------------------------------------------------------
- weights/best.pt: the checkpoint with the best validation fitness; copied
  into the repo as weights/<model>_yolo26n_seg_best.pt
- results.csv, results.png, val_batch*_pred.jpg: training curves and
  predictions on the validation pages.

Note on the run folders actually on Drive
-----------------------------------------
During the assignment one training cell was reused for b1 and b2, so the
folders got different names from the ones used below:
  b1  -> runs/b1_yolo26n_seg_1024_e300-2
  b2  -> runs/b1_yolo26n_seg_1024_e300   (to be renamed b2_yolo26n_seg_1024_e300)
The weights in the repo are named correctly; the checkpoints store their run
name and training date, which confirms which is which.
'''
"""

# Cell 1: Setup: GPU check, install, imports, Google Drive

import subprocess
import sys
import zipfile
from pathlib import Path

# Which GPU did Colab give us? (training on CPU would take many hours)
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"],
                     capture_output=True, text=True).stdout)

# Ultralytics version
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.254"], check=True)

import cv2
import numpy as np
from google.colab import drive
from IPython.display import Image, SVG, display
from ultralytics import YOLO

drive.mount("/content/drive")

DRIVE = Path("/content/drive/MyDrive/DAR_2C")   # inputs and run folders
RUNS = DRIVE / "runs"                           # one folder per training run
LOCAL = Path("/content")                        # datasets are unzipped here (faster than Drive)

print(sorted(p.name for p in DRIVE.iterdir()))

# Cell 2: settings shared by every training run

# Every model starts from the same COCO-pretrained weights with these settings,
# so differences between models come from the training data only.

BASE_WEIGHTS = "yolo26n-seg.pt"  # nano instance-segmentation model, 2.7 M parameters

TRAIN_SETTINGS = dict(
    imgsz=1024,     # pages are resized so the long side is 1024 px
    batch=4,        # 4 pages per training step (fits the T4's 15 GB)
    patience=100,   # stop if val fitness (mostly mask mAP@50:95) has not improved for 100 epochs
    fliplr=0.0,     # no left-right flips: mirrored handwriting is not valid text (default 0.5)
    seed=42,
)

# Cell 3: helper functions

def unzip_dataset(zip_name):
    """Unzip a dataset from Drive to /content and point its data.yaml there.

    The zip holds data.yaml, images/{train,val}/ and labels/{train,val}/.
    data.yaml was written on the Mac, so its first line (path:) is replaced
    with the Colab path. Returns the path of data.yaml.
    """
    name = Path(zip_name).stem
    zipfile.ZipFile(DRIVE / zip_name).extractall(LOCAL)
    yaml_path = LOCAL / name / "data.yaml"
    lines = yaml_path.read_text().splitlines()
    lines[0] = f"path: {LOCAL / name}"
    yaml_path.write_text("\n".join(lines) + "\n")

    n_train = len(list((LOCAL / name / "images" / "train").glob("*.jpg")))
    n_val = len(list((LOCAL / name / "images" / "val").glob("*.jpg")))
    print(f"{name}: {n_train} train / {n_val} val pages")
    return yaml_path


def train(data_yaml, run_name, epochs, **overrides):
    """Train a new model from the COCO weights; results go to RUNS/run_name.

    exist_ok=False: if RUNS/run_name already exists, Ultralytics creates
    run_name-2 instead of overwriting it, so check the printed folder name.
    """
    model = YOLO(BASE_WEIGHTS)
    settings = {**TRAIN_SETTINGS, **overrides}
    model.train(data=str(data_yaml), epochs=epochs, project=str(RUNS),
                name=run_name, exist_ok=False, **settings)
    print("saved in", model.trainer.save_dir)
    return model.trainer.save_dir


def validate(run_dir, data_yaml):
    """Validate a run's best.pt on its val pages and show its curves and predictions."""
    run_dir = Path(run_dir)
    best = YOLO(run_dir / "weights" / "best.pt")
    metrics = best.val(data=str(data_yaml), imgsz=TRAIN_SETTINGS["imgsz"], batch=2)
    print("mask mAP@50 (all classes):   ", round(metrics.seg.map50, 3))
    print("mask mAP@50:95 (all classes):", round(metrics.seg.map, 3))
    display(SVG(filename=str(run_dir / "results.svg")) if (run_dir / "results.svg").exists()
            else Image(filename=str(run_dir / "results.png"), width=900))     # training curves
    display(Image(filename=str(run_dir / "val_batch0_pred.jpg"), width=900))  # predictions on val pages
    return metrics

# Cell 4: model b1, first try - batch 1 (8 train / 2 val), 100 epochs
# Result: underfitting (losses still falling, val mAP low), so not used further.

b1_yaml = unzip_dataset("yolo_bentham_b1.zip")
b1_e100_dir = train(b1_yaml, "b1_yolo26n_seg_1024_e100", epochs=100, patience=30)
validate(b1_e100_dir, b1_yaml)

# Cell 5: model b1 - batch 1 (8 train / 2 val), 300 epochs
# This is the model called "b1" in the report (weights/b1_yolo26n_seg_best.pt).

b1_dir = train(b1_yaml, "b1_yolo26n_seg_1024_e300", epochs=300)
validate(b1_dir, b1_yaml)

# Cell 6: pre-annotate batch 2 with b1, as a zip that CVAT can import

PREANNOT_CONF = 0.4   # keep only fairly confident predictions; low ones would add work in CVAT
SIMPLIFY_PX = 8       # simplify mask outlines to fewer points (cv2.approxPolyDP epsilon)
CLASS_NAMES = {0: "text-line", 1: "marginal_note", 2: "stamp"}


def mask_to_polygon_line(cls, polygon, width, height):
    """One YOLO label line 'cls x1 y1 x2 y2 ...' (coordinates 0-1), or None if too small."""
    simple = cv2.approxPolyDP(polygon.astype(np.float32).reshape(-1, 1, 2),
                              epsilon=SIMPLIFY_PX, closed=True).reshape(-1, 2)
    if len(simple) < 3:  # a polygon needs at least 3 points
        return None
    xy = (simple / [width, height]).flatten()
    return f"{cls} " + " ".join(f"{v:.6f}" for v in xy)


# b1_dir comes from Cell 5.
# b1_dir = RUNS / "b1_yolo26n_seg_1024_e300-2"   (the folder name used during the assignment)
b1 = YOLO(Path(b1_dir) / "weights" / "best.pt")
pages = sorted((DRIVE / "batch-02").glob("*.jpg"))
pre = LOCAL / "preannot"
(pre / "labels" / "train").mkdir(parents=True, exist_ok=True)

for page in pages:
    r = b1.predict(page, imgsz=TRAIN_SETTINGS["imgsz"], conf=PREANNOT_CONF, iou=0.5,
                   retina_masks=True, verbose=False)[0]  # retina_masks: masks at full page size
    height, width = r.orig_shape
    lines = []
    if r.masks is not None:
        for cls, polygon in zip(r.boxes.cls.int().tolist(), r.masks.xy):
            if len(polygon) >= 3:
                line = mask_to_polygon_line(cls, polygon, width, height)
                if line:
                    lines.append(line)
    (pre / "labels" / "train" / f"{page.stem}.txt").write_text("\n".join(lines) + "\n")
    print(page.stem, len(lines), "polygons")

# The layout CVAT expects for "Ultralytics YOLO Segmentation 1.0"
(pre / "data.yaml").write_text(
    "names:\n" + "".join(f"  {i}: {n}\n" for i, n in CLASS_NAMES.items())
    + "path: .\ntrain: train.txt\n")
(pre / "train.txt").write_text("\n".join(f"data/images/train/{p.name}" for p in pages) + "\n")

with zipfile.ZipFile(DRIVE / "batch-02_preannot.zip", "w") as z:
    for f in sorted(pre.rglob("*")):
        if f.is_file():
            z.write(f, f.relative_to(pre))
print("written:", DRIVE / "batch-02_preannot.zip")

# Next: import the zip into the CVAT task of batch 2, correct, export, rebuild the dataset.

# Cell 7: model b2 - batches 1 + 2 (16 train / 4 val), 300 epochs
# The final model (weights/b2_yolo26n_seg_best.pt).

b2_yaml = unzip_dataset("yolo_bentham_b2.zip")
b2_dir = train(b2_yaml, "b2_yolo26n_seg_1024_e300", epochs=300)
validate(b2_dir, b2_yaml)

# Cell 8: model p04 - 4 of b1's 8 training pages, the same 4 val pages as b2, 300 epochs
# Only for the learning curve (4 -> 8 -> 16 pages).

p04_yaml = unzip_dataset("yolo_bentham_p04.zip")
p04_dir = train(p04_yaml, "p04_yolo26n_seg_1024_e300", epochs=300)
validate(p04_dir, p04_yaml)